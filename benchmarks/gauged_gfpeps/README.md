# Fermions and a U(1) gauge field in a projected entangled pair state (arXiv:1507.08837)

E. Zohar, M. Burrello, T. B. Wahl, and J. I. Cirac, _Fermionic projected entangled pair states and local U(1) gauge theories_, Ann. Phys. **363**, 385 (2015), [arXiv:1507.08837](https://arxiv.org/abs/1507.08837), construct states of fermions on the sites of a square lattice and of an electric field on its links. The field on a link has the flux $-1$, 0 or 1, and a line of flux can begin or end only at a site with a charge. The state is a superposition of all such patterns. The amplitude of a pattern is a product of one factor for every site. It depends on three real parameters:

- $y$ for a line of flux that passes straight through the site,
- $z / \sqrt 2$ for a line that turns there,
- $t$ for a line that begins or ends there. For $t = 0$ there is no matter, and all lines are closed.

Figs. 4 to 6 show the fermions without the gauge field. They are in the ground state of a superconductor with pairs of angular momentum one. All other figures belong to a cylinder of infinite length with $L_1$ sites around it. The operator that adds two rows of sites to the cylinder has the largest eigenvalues $\lambda_1$ and $\lambda_2$, and $\Delta = 1 - \lambda_2 / \lambda_1$ is called the gap. Without matter, lines with a small gap separate four phases A, B, C and D in the plane of $y$ and $z$. The paper keeps these names for $t = 1$, where it finds no such line between B and C.

- Figs. 8, 13 and 18 show the gap.
- Figs. 12, 16, 18 and 19 show the Wilson loop $W(l_1, l_2)$, the expectation value of the operator that adds a closed line of flux along a rectangle with sides of $l_1$ and $l_2$ links. If $-\ln W$ grows with the area of the rectangle, static charges are confined. If it grows with the perimeter, they are not.
- Fig. 10 shows the correlation of two loops around the cylinder.
- Figs. 14 and 18 show the expectation value of a string of flux between two fermions. Fig. 17 shows the order parameter $\rho$, the expectation value of half a Wilson loop that ends at two fermions, divided by the square root of that of the whole loop.
- Fig. 18 also shows the 't Hooft loop, which measures the flux through a closed curve.

~~~sh
python benchmarks/gauged_gfpeps/reproduce_1507_08837.py --stage run --workers 10  # 344 runs, 200 hours of processes
python benchmarks/gauged_gfpeps/reproduce_1507_08837.py --stage collect           # tables and figures
python benchmarks/gauged_gfpeps/reproduce_1507_08837.py --stage plot              # only the figures
~~~

Nearly all the time goes into the maps of Fig. 8 for $L_1 = 8$, where a row of the cylinder has $6^8$ amplitudes. [`digitize_1507_08837.py`](digitize_1507_08837.py) reads the published values from the figure files in the arXiv source. Our figures have the layout of the published ones: [4](repro_1507_fig04_bloch.pdf), [5](repro_1507_fig05_phasediag.pdf), [6](repro_1507_fig06_realspace.pdf), [8](repro_1507_fig08_gap_maps.pdf), [10](repro_1507_fig10_wilsoncorr.pdf), [12](repro_1507_fig12_wloops_t0.pdf), [13](repro_1507_fig13_increase_t.pdf), [14](repro_1507_fig14_mesons.pdf), [16](repro_1507_fig16_wloops_t1.pdf), [17](repro_1507_fig17_horseshoe.pdf), [18](repro_1507_fig18_phase_trans.pdf) and [19](repro_1507_fig19_wilson_diag.pdf). The other figures of the paper are sketches.

## How to obtain the published figures

Figs. 4, 5, 12, 14 and 17 follow from the settings that the paper states. For the others, we inferred these settings from the published values:

- **Fig. 6.** Our calculation gives correlations between different sites that are 2,500 times larger than the published ones. This is the number of sites, so the Fourier transform was probably divided by it once too often. Our figure shows the larger values.
- **Fig. 8.** The points have a distance of 0.05 in $y$ and in $\sqrt 2 z$.
- **Fig. 10.** The cylinder has $L_1 = 4$ and not 6, and the loops are $l_2 + 1$ rows apart.
- **Fig. 13.** The curves belong to $\sqrt 2 z = 5$, 2.5, 0.1 and 0.1. The legend of the figure gives $z = 5$, 1.77, 0.1 and 0.1, so three of its four values are too large by a factor of $\sqrt 2$.
- **Fig. 16.** The figure leaves out the 30 loops with two even sides. Ours shows them in gray.
- **Fig. 18.** The gap belongs to $L_1 = 8$ and $\sqrt 2 z = 2.1$, a point of the grid of Fig. 8, and not to $L_1 = 6$ and $z = 1.5$. The loops and the string follow from the settings in the caption.
- **Fig. 19.** The circumference, which the paper does not give, is $L_1 = 8$.

## Differences from the published values

The table gives the absolute differences of our values from the published ones, for the settings above. [`agreement.csv`](data/agreement.csv) also has them for the settings that the paper states. In Figs. 12, 14 and 16, the symbols are rounded to a raster with the given step.

| Figure | Quantity | Points | Median | Largest | Step of the raster or of the colors |
|---|---|---:|---:|---:|---:|
| 4 | position on the color scale, which runs from 0 to 1 | 99,060 | 0.007 | 0.19 | 0.016 |
| 6 | $\ln$ of the correlations, divided by 2,500 | 415 | 0.13 | 0.56 | 0.7 |
| 8 | gap | 40,666 | 0.004 | 0.016 | 0.016 |
| 10 | $\log_{10}$ of the correlation | 30 | 0.003 | 0.07 | |
| 12 | $-\ln W$ | 408 | 0.07 | 0.20 | 0.2 to 0.4 |
| 13 | gap | 96 | 0.0002 | 0.0005 | |
| | gap in the inset | 71 | 0.0000006 | 0.000003 | |
| 14 | $\ln$ of the string | 42 | 0.07 | 0.20 | 0.2 |
| 16 | $-\ln W$ | 440 | 0.3 | 1.4 | 0.4 to 1.4 |
| 17 | $\ln \rho$ | 34 | 0.008 | 0.022 | |
| 18 | $\log_{10}$ of the Wilson loop and of the string | 120 | 0.0008 | 0.003 | |
| | gap and 't Hooft loop | 111 | 0.0003 | 0.0008 | |
| 19 | $W$, which is at most 0.0017 | 39 | 0.000001 | 0.00002 | |

- **Fig. 4.** The largest differences are at a narrow ring in the panels of $R$, where one pixel changes the color much. For 99% of the pixels, the difference is at most 0.06.
- **Fig. 8.** At 59 points around $(y, z) = (\pm 1, 0)$, the published map for $t = 0$ and $L_1 = 8$ is white, because the calculation of the eigenvalues did not converge. Ours converges at all points. For $t = 0$ and $z = 0$, where the state is a product of chains, our values agree with the exact gap $1 - \min(y^4, y^{-4})$ to $10^{-15}$.
- **Fig. 10.** The table leaves out the last two points of phase D. They differ by $2 \cdot 10^{-20}$ and $5 \cdot 10^{-20}$. The correlation is a small difference of two numbers, here of $W^2 = 1.8 \cdot 10^{-4}$, whose rounding error is $4 \cdot 10^{-20}$. Our calculation avoids this difference.

## Area law of the Wilson loops

The paper studies the loops without matter through the Creutz ratio

$$
\chi(l_1, l_2) = -\ln \frac{W(l_1, l_2) W(l_1 - 1, l_2 - 1)}{W(l_1 - 1, l_2) W(l_1, l_2 - 1)} .
$$

For large loops, it tends to a positive number if $-\ln W$ grows with the area, and to zero if it grows with the perimeter. Because the cylinder is periodic, only widths up to $L_1 / 2$ count. The table gives the ratio at $l_2 = 20$, from [`creutz_ratios.csv`](data/creutz_ratios.csv) and [`wilson_loops.csv`](data/wilson_loops.csv). Where we have both, the values for $L_1 = 8$ and $L_1 = 9$ differ by at most 2%.

| Phase | $(y, z)$ | $L_1$ | $l_1 = 2$ | $l_1 = 3$ | $l_1 = 4$ |
|---|---|---:|---:|---:|---:|
| A | (0.32, 2.42) | 9 | 1.570 | 0.0904 | 0.0018 |
| A | (0.1, 4) | 9 | 3.675 | 0.0855 | 0.00017 |
| A | (0, 5) | 9 | 6.215 | 4.403 | −3.487 |
| B | (1.32, 1.77) | 8 | 0.670 | 0.670 | 0.670 |
| B | (1, 1) | 9 | 0.439 | 0.425 | 0.421 |
| C | (0.1, 0.1) | 9 | 0.0049 | $5.0 \cdot 10^{-5}$ | $5.0 \cdot 10^{-7}$ |
| D | (5, 0.1) | 8 | $3.1 \cdot 10^{-9}$ | $1.2 \cdot 10^{-10}$ | $4.7 \cdot 10^{-12}$ |

- **Phases B, C and D.** The ratio stays constant in B and falls quickly in C and D, as in the paper. The paper gives $5 \cdot 10^{-7}$ as the value of phase C at $y = z = 1$. This number belongs to $y = z = 0.1$. The point $(1, 1)$ lies in phase B: on the straight line from there to $(1.32, 1.77)$, the gap stays above 0.9.
- **Phase A with $y \ne 0$.** For $(0.32, 2.42)$ and $L_1 = 6$, the paper gives about 1.5 and 0.08 for $l_1 = 2$ and 3, and we get 1.57 and 0.089. It finds the numbers of this phase difficult to interpret but believes that static charges are confined. In our calculation, the ratio falls by a factor between 17 and 500 when the loop becomes one link wider. The factors are 25 to 100 in C and D. Up to a width of four links, we see no area law.
- **Phase A with $y = 0$.** The paper reports a ratio with an alternating sign for $L_1 = 8$ and 9, and names rounding errors as a possible reason. We find such an alternation at $y = 0$, where every line of flux turns at every site. For the widths that the paper names, from 3 to $L_1 - 2$, and heights from 3 on, the sign follows the parity of $l_1 + l_2$, not that of the area. Up to a width of four, the values for $L_1 = 8$ and $L_1 = 9$ differ by less than one part in a million, so rounding is not the reason. The mean of four neighboring ratios, for the widths $l_1 - 1$ and $l_1$ and the heights 19 and 20, falls from 3.55 for $l_1 = 3$ to 0.46 for $l_1 = 4$. At $(0.1, 4)$, only the loops with $3 \times 3$ and $4 \times 4$ links still have a negative ratio, among those with a width of up to four.

## Results that are not yet on the benchmark page

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/zohar_2015_gauged_gfpeps/) compares the figures by eye and with single values that it reads from the plots.

- It has other numbers of points in Fig. 8, 101 for $y$ and 71 for $z$.
- It takes the correlations of Fig. 6 as they are, without the factor of 2,500.
- It takes two of the values of $z$ in the legend of Fig. 13 as they are, for the points $(0.1, 0.1)$ and $(5, 0.1)$.
- It asks which settings belong to Figs. 10 and 19 and to a third curve of Fig. 13, and whether the gap belongs to one row or to two. The values above answer these questions.
- It has the gap of Fig. 18 for $L_1 = 6$ and $z = 1.5$.
- It has no ratios for phase A.
