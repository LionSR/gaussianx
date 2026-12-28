# Superconductor and charge-density wave of the Holstein model

Calculations for Figs. 12 and 13 of

> T. Shi, E. Demler, and J. I. Cirac, *Variational study of fermionic and bosonic systems with non-Gaussian states: Theory and applications*, Annals of Physics **390**, 245 (2018), [arXiv:1707.05902v1](https://arxiv.org/abs/1707.05902v1).

Electrons with spin hop on a square lattice with periodic boundaries. Each site $j$ has an oscillator with the position $x_j = b_j + b_j^\dagger$, which couples to the number of electrons on the site:

$$H = -t_0 \sum_{\langle ij \rangle \sigma} \left( c_{i\sigma}^\dagger c_{j\sigma} + \text{h.c.} \right) + \omega_0 \sum_j b_j^\dagger b_j + g \sum_{j\sigma} x_j c_{j\sigma}^\dagger c_{j\sigma} ~.$$

The hopping amplitude $t_0$ is the unit of energy, and $\omega_0 = 10$. The variational state is a Gaussian state of the electrons and oscillators, followed by a unitary transformation in which every electron displaces the oscillators around it ([equations](../README.md#stationary-equations)). Both figures belong to zero temperature, $10 \times 10$ sites and a given chemical potential $\mu$.

Two phases compete: a superconductor (SC) with the gap $\Delta$, and a charge-density wave (CDW) with the densities $n_\sigma + \rho_s$ and $n_\sigma - \rho_s$ per spin on the two sublattices. We calculate the stationary state of each phase, starting from a state with its symmetry. The figures show the phase with the lower grand potential $\Omega = E - 2 \mu n_\sigma$ per site, where $E$ is the energy per site.

Fig. 12 shows $\Delta$, $n_\sigma$ and $\rho_s$ against $\mu$ for $g = 4$, 5, 6 and 7. Fig. 13 shows maps for $g = 5$: (a) the pair field $\Delta_k$ of the SC at $\mu = -5.3$ for all momenta $k$, (b) the mean position $\langle x_j \rangle$ of the oscillator on every site in the CDW at $\mu = -5$, and (c, d) the variance of the positions in the Gaussian state for all momenta $q$, in the same two phases.

The [benchmark page](../../../docs/benchmarks/electron_phonon/shi_2018_ngs.yml) shows the published figures next to ours. The model code is [`gaussianx.models.holstein.two_sublattice`](../../../src/gaussianx/models/holstein/two_sublattice.py). From the repository root:

~~~sh
python benchmarks/sublattice/scans/reproduce_1707_05902.py --workers 4      # the runs
python benchmarks/sublattice/scans/reproduce_1707_05902.py --stage collect  # the data files and the figures
python -m pytest test/variational/test_two_sublattice.py
~~~

The 27 runs take 14 minutes in total on one core. The second step takes a few seconds.

| File | Content | Figure |
|---|---|---|
| `scan.csv` | grand potential and filling of both phases, gap of the SC and staggered density of the CDW, in steps of 0.005 in $\mu$ | 12 |
| `edges.csv` | chemical potential at which both phases have the same grand potential, and the stationary state between them, on three lattices | 12 |
| `sizes.csv` | largest changes of the curves on larger lattices | 12 |
| `maps.nc`, `ranges.csv` | the maps, and their smallest and largest values on three lattices | 13 |
| `spacing.csv`, `agreement.csv` | distances between the published lines and ours | 12, 13 |
| [`repro_1707_fig12.pdf`](repro_1707_fig12.pdf), [`repro_1707_fig13.pdf`](repro_1707_fig13.pdf) | our figures | 12, 13 |
| `published_curves.csv`, `published_contours.csv`, `published_bars.csv` | values that `digitize_1707_05902.py` reads from the published figures | 12, 13 |

## Agreement with the published figures

The published figures are bitmaps with 304 to 372 rows of pixels in a panel. The table gives the root-mean-square distance between the published points and our lines. The largest distance is 2.0 pixels in Fig. 12 and 2.7 pixels in Fig. 13.

| Figure | Published values | Distance in pixels |
|---|---|---|
| 12(a–d), $\Delta$ | 1363 points | 0.4 to 0.6 |
| 12(a–d), $n_\sigma$ | 148 points | 0.3 to 0.6 |
| 12(a–d), $\rho_s$ | 80 points | 0.3 to 0.9 |
| 13(a, c, d) | 1373 points on 26 contour lines | 0.9, 0.9 and 0.6 |
| 13(a–d) | the eight ends of the color bars | at most 1.0 |

In Fig. 13(b) the displacements take only two values, $-1.840$ on the sites with more electrons and $-0.160$ on the others.

## What the paper does not state

- **The spacing of the points in Fig. 12.** The published curves are straight lines between points. We infer the spacing 0.1 in (a, b) and 0.05 in (c, d), counted from the symmetric point $\mu = -2 g^2 / \omega_0$. Of seven spacings between 0.02 and 0.2, only this one keeps every published point of the gap within 4 pixels of our line. With the others the largest distance is 5 to 356 pixels. Our colored lines connect the same points, and the thin gray lines belong to the fine scan.
- **The contour lines in Fig. 13** lie at multiples of 0.0005 in (a), 0.2 in (b) and 0.005 in (c, d). These are the levels that the function `contourf` of MATLAB chooses for our data. The color bars run from the smallest value to the highest of these lines, 1.874, $-0.2$, 1.05 and 1.03, and not to the largest value, which is 1.8741, $-0.160$, 1.0547 and 1.0334.

The gap in Fig. 12 is the mean of the pair field $\Delta_k$ of Fig. 13(a) over all momenta, as the text says. For $g = 5$ and $\mu = -5.3$ it is 1.8715. Quantities that could also be plotted have other values: the smallest energy of a quasiparticle, 1.8752, the pair amplitude $\vert\langle c_{j\downarrow} c_{j\uparrow} \rangle\vert = 0.2531$ of the electrons, and that of the Gaussian state before the transformation, 0.3780.

## What the results mean

- **The transition is a jump.** Both phases are stationary states on both sides of it, and their grand potentials cross at the values of $\mu$ in the table. The other edge of the CDW lies at $-4 g^2 / \omega_0 - \mu$, where electrons and holes are exchanged. The slanted lines next to the CDW in the published figure connect the last point of one phase with the first point of the other.

  | $g$ | $\mu$ | $n_\sigma$ of the SC | $\Delta$ of the SC | $\rho_s$ of the CDW | $\Omega$ of the state with both orders, relative to the phases |
  |---:|---:|---:|---:|---:|---:|
  | 4 | $-3.434455$ | 0.3878 | 0.9370 | 0.3333 | 0.0044 |
  | 5 | $-5.298993$ | 0.3137 | 1.8727 | 0.4200 | 0.0151 |
  | 6 | $-7.489089$ | 0.2274 | 2.7607 | 0.4621 | 0.0258 |
  | 7 | $-10.041292$ | 0.1206 | 3.0753 | 0.4811 | 0.0331 |

  The filling of the CDW is 1/2. A large lattice with a filling between that of the SC and 1/2 therefore separates into the two phases. A state with both orders is stationary, too, but its grand potential is higher.
- **For $g = 4$ the figure shows effects of the small lattice.** The peak of the gap at $\mu = -5.2$ and its zero at $-5.1$, where one electron of each spin fills the state with momentum zero, do not exist on $50 \times 50$ sites. The gap changes there by up to 0.09. For $g \ge 5$ it changes by less than 0.004, and the values in Fig. 13 change by less than $4 \times 10^{-5}$.

## Checks

- **Convergence.** The states of both phases fulfill the stationary equations within $10^{-10}$, and the states with both orders within $10^{-9}$. Near the onset of the pairing this takes up to $10^5$ steps.
- **Symmetry.** The exchange of electrons and holes relates the states at $\mu$ and at $-4 g^2 / \omega_0 - \mu$. Their gaps and fillings fulfill this relation within $10^{-12}$.
- **Tests.** `test/variational/test_two_sublattice.py` compares the solver with a calculation in real space that assumes no symmetry, the energy with that of the general non-Gaussian state, and both phases at half filling with their own solvers.

The states have two sites in the unit cell, real amplitudes and equal numbers of both spins. Orders with longer periods and domains are not included; [domains](../../domains/README.md) treats them at finite temperature.

## Results that are not yet on the benchmark page

- The page says that the paper rounds the upper ends of the color bars in Fig. 13. They are the highest contour lines.
- The numbers of compared points and the times of the calculations have changed.
- The figures on the page come from earlier scripts and use other contour lines.
