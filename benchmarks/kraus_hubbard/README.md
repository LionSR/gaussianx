# Three tests of variational methods for Hubbard fermions

The [comparison](https://sirui-lu.com/gaussianx/benchmarks/fermi_hubbard/kraus_hubbard/)
follows each cited revision separately. The hopping $t$ is the energy unit.
The scripts use the spin order $(\downarrow,\uparrow)$, with sites in the
order of `PeriodicLattice`. Energies below are total unless the text specifies
a density. The reported stopping test concerns a particular stationary state.
For Figs. 15, 17 and 18 an interval calculation proves global minimality at
specified external potentials.

## Reading the results

Use the repository root as the working directory. Install the `benchmarks`
extra. The archived tables and arrays suffice for the following commands.

```sh
python benchmarks/hubbard_fgs/projector_analysis.py
python benchmarks/kraus_hubbard/compare_equilibrium.py
python benchmarks/kraus_hubbard/free_shell.py
python benchmarks/kraus_hubbard/compare_maps.py
python benchmarks/kraus_hubbard/reproduce_1005_5284.py --plot-only
python benchmarks/kraus_hubbard/reproduce_1305_4577.py --stage plot
python benchmarks/kraus_hubbard/reproduce_1206_3102.py --stage plot
```

To obtain the published coordinates independently, install the `digitize`
extra and unpack the TeX sources of
[1005.5284v2](https://arxiv.org/src/1005.5284v2),
[1305.4577v2](https://arxiv.org/src/1305.4577v2) and
[1206.3102v2](https://arxiv.org/src/1206.3102v2).
Supply the directory containing the original figure files for each paper.

```sh
python benchmarks/kraus_hubbard/digitize_equilibrium.py /path/to/1005.5284v2
python benchmarks/kraus_hubbard/digitize_1005_5284.py /path/to/1005.5284v2
python benchmarks/kraus_hubbard/digitize_maps.py /path/to/1005.5284v2
python benchmarks/kraus_hubbard/digitize_ramps.py /path/to/1005.5284v2
python benchmarks/kraus_hubbard/digitize_1305_4577.py /path/to/1305.4577v2
python benchmarks/kraus_hubbard/digitize_1206_3102.py /path/to/1206.3102v2
python benchmarks/kraus_hubbard/digitize_varney.py /path/to/varneyleebai09.pdf
```

The last command reads [Varney et al., Fig. 4](https://web.cs.ucdavis.edu/~bai/publications/varneyleebai09.pdf).
The tables with prefix `published_` use only the paper drawings. Coordinate
bounds express the precision of the drawing under the stated calibration.
The vertices of a path are correlated. An agreement count is descriptive,
without a binomial interpretation.

## Equilibrium and ramps

[Kraus and Cirac](https://arxiv.org/abs/1005.5284v2) use
$u\sum_i(n_{i\downarrow}-1/2)(n_{i\uparrow}-1/2)$.
On $V$ sites this equals $u\sum_i n_{i\downarrow}n_{i\uparrow}-uN/2+uV/4$.
An additive constant matters for the free energy. The linear term also
changes the selected state when $N$ is free.

- [Homogeneous states](uniform.py) compare imaginary-time descent with the gap and number equations. The [critical fits](1005_5284_critical_fits.csv) retain the temperature window, lattice size, update count and residual. Limiting a fixed-point iteration to reproduce a drawn curve can leave an appreciable residual.
- [Magnetic correlations](1005_5284_fig10_11_comparison.csv) give a check on the spin direction. Fit its squared projection on the measurement axis from Fig. 10 alone. Fourier transformation then predicts Fig. 11. At half filling with attractive interaction, use the zero-curvature data of Fig. 18 to fix the pairing component of the degenerate order parameter.
- [Trapped states](trap_scan.py) compare minimization at fixed potential, minimization in fixed particle and spin sectors, and imaginary-time evolution. The [fixed-number archive](data_1005/number_sectors.csv) preserves the failed and repeated descents. Of 38,740 recorded descents, 38,590 met the tolerance. The lowest eligible state at each of the 1,764 grid points met the stopping criterion. The [colour comparison](1005_5284_fig15_comparison.csv) includes all four choices of corner. The [Fig. 12 trajectories](1005_5284_fig12_flow.csv) include a step-limit extension for one of 621 starts.
- [Thermal states](trap_thermal.py) test fixing the potential against fixing the density in the central four sites. For Fig. 17 the [particle-number contours](1005_5284_fig17_particles_comparison.csv) test the axis convention separately from the pairing colours. The transformation $(u,\mu)\mapsto(-2\mu,-u/2)$ exchanges the normalized axes. The low-density display threshold in the colour comparison is inferred.
- [Ramps](ramps.py) use the printed endpoints and an alternative speed inferred from Fig. 21. The latter traverses twenty interaction units in time $T_f$. The [reading comparisons](1005_5284_ramp_comparison.csv) and [time-step checks](1005_5284_ramp_checks.csv) are separate. In Figs. 23 and 24 each leg lasts $T_f$. The energy in Fig. 23 is relative to the infinite-temperature trace, $150+1650V_t$ in hopping units.
- [Projector estimates](1005_5284_projector.csv) provide independent references for Figs. 7 and 9. The half-filled attractive and repulsive calculations are related by a particle–hole transformation on one spin. For $g>0$ the unshifted energies per site obey $e(g)=e(-g)+g/2$. For the projector runs and their statistical checks see the [shared calculation](../hubbard_fgs/README.md). For a separate historical comparison, [Hirsch, p. 4410](https://people.smp.uq.edu.au/JoelCorney/biborb/bibs/Hubbard/papers/Hirsch1985a.pdf#page=8) gives three energies extrapolated to zero temperature. The central values account for eight of nine ratios at $u=2,4,8$. The authors also cite [Giamarchi and Lhuillier](https://doi.org/10.1103/PhysRevB.43.12943) for Fig. 7. The denominator at $u=10$ is left open. Recovering it from Fig. 7 would make the comparison circular.

For the 12 error ratios in Fig. 7 and the eight Monte Carlo
markers in Fig. 9, none of the 95% sampling intervals in the new
projection intersects the published reading interval. For example,
at $u=4$ on the $10\times10$ square the published Monte Carlo moment
is $0.77$ while the projection gives $0.74934$ with standard error
$0.00022$. The plotted bars show one standard error. The [checks on
time step and length](../hubbard_fgs/README.md#sampling-checks-and-comparison-with-the-drawings)
show why the bars alone cannot settle a discrepancy between two methods.

### Normalization of the pairing

Write $F_{kl}=\langle c_k c_l\rangle$. The sum $B=\sum_{kl}|F_{kl}|^2$
counts both orders of each pair. With $V$ spinful sites, Eq. (28) of
the paper gives $2B/(2V)=B/V$. For the trapped curves labelled
"per particle" the comparison uses $B/\langle N\rangle$. It reduces to
Eq. (28) at half filling. In GaussianX the two quantities are
`gaussian_pairing(state)` and `gaussian_pairing_per_particle(state) / 2`.

At fixed potential $\mu=-u/2$, the three nonzero curvatures in Fig. 18
give 30 points with $u<0$. In the [self-consistent solutions](1005_5284_trap_pairing.csv),
$B/\langle N\rangle$ agrees at 27. Both $B/V$ and $2B/\langle N\rangle$
agree at two. These counts motivate the normalization used for the trap.
[Independent imaginary-time solutions](1005_5284_fig18_comparison.csv)
give all three normalizations for each starting frame. For $u>0$ the
same trajectories enter the comparison with Fig. 15. For $u<0$ run
`python benchmarks/kraus_hubbard/trap_scan.py --part pairing` for
[three starts](1005_5284_pairing_flow.csv) per trapped point in Fig. 18
and twelve per disputed attractive point in Fig. 15.

## The approach to the transition in Fig. 5 and Table I

There are two ways to read Fig. 5. At the resolution of the drawn
stroke all 600 ordinates contain the equilibrium solution with the
direction of the order parameter fixed by Fig. 18. The vector paths in
`Pairing_finite_T_final.pdf` allow a more stringent check. They retain
[359 vertices](published_1005_5284_fig5_vertices.csv), including the
endpoints of straight segments along the axis. For each vertex the
reading error of 0.13 PDF point includes rounding of the position and
frame. This identifies a unique point on the stated $\Delta\beta=0.01$
mesh and gives an uncertainty of 0.000319 or less in $P$.

Take the gap at zero temperature as initial value at $\beta=1.20$.
Decrease $\beta$ by 0.01 after $k$ Gibbs updates and carry the last gap
to the new temperature. Keep the same direction from Fig. 18. Compare
only the actual vertices at their mesh points. The gap residual in
[the comparison](1005_5284_fig5_vertices.csv) is the absolute change
in gap under one more update. The row with `steps=0` solves the gap
equation separately at every temperature.

| Calculation | Within the coordinate error | Including the direction uncertainty |
|---|---:|---:|
| Equilibrium | 346 | 346 |
| 10 updates | 268 | 277 |
| 50 updates | 333 | 333 |
| 100 updates | 359 | 359 |
| 200 updates | 346 | 346 |

All 13 discrepancies at equilibrium are within one mesh step of a
marked point. At $u=-6$, $\beta=0.77$ the vertex reads $0.004898$,
the equilibrium value is $0.001444$ and 100 steps give $0.004893$.
The largest residual after 100 steps is $0.002519$ or less, compared
with less than $1.4\times10^{-15}$ at equilibrium. The update count
was chosen by inspecting the drawing. Other counts can agree as well.

In fact all constant positive integer counts from 95 to 110 agree
at all 359 vertices with the direction fixed at its central estimate.
The two neighbouring counts fail even with the direction allowance.
At $u=-10$ and $\beta=0.42$ the reading is $0.00347$ to five
decimals. The prediction is $0.003834$ at 94 steps and $0.003126$
at 111 steps. After allowing for both uncertainties the first
exceeds the interval by more than $0.000041$, and the second falls
short by more than $0.000022$.

This [test of the endpoints](1005_5284_fig5_slopes.csv) suffices to
exclude every smaller or larger constant count for this schedule.
Indeed, the update $F_\beta$ [below](#a-bound-from-two-consecutive-temperatures)
is increasing in its argument and in $\beta$. Starting with the
zero-temperature gap, each update along the warming path decreases
the gap or leaves it unchanged. At each fixed mesh point the gap
and each pairing amplitude therefore decrease with the number of
steps. A positive fixed direction weight preserves this ordering.

The agreement of the curves does not select a common count for
the six exponents in Table I. For the nine-point fit below, among
the admissible counts only 95 gives $1.04$ after rounding at $u=-8$.
At $u=-9$ this choice gives $1.13303$, while the table gives $1.14$.
There the first count giving $1.14$ is 98. The test concerns this
particular fitting prescription.

One can also check Table I using only the drawing. Round the marked
abscissa to the mesh point $\beta_0$. At the first nine mesh points
strictly above $\beta_0$ all six paths have vertices. Put
$x_i=1/\beta_0-1/\beta_i$ and $a_i=\log x_i$. The fitted logarithmic
slope is

$$
 \gamma=\sum_i c_i\log P_i,\qquad
 c_i=\frac{a_i-\bar a}{\sum_j(a_j-\bar a)^2}.
$$

With ordinate errors $d_i$ a lower bound is obtained by replacing
$P_i$ with $P_i-\mathrm{sgn}(c_i)d_i$. Reversing the sign gives an
upper bound. This uses a common fixed grid and permits all coordinate
errors in the stated intervals. A common multiplicative change in
$P_i$ cancels. All six printed exponents belong to the
[slope intervals](1005_5284_fig5_slopes.csv). For example, at $u=-8$
the interval is $[1.03930,1.06150]$ and the paper gives $1.04$.
The 100-step prediction $1.04716$ rounds to $1.05$.
The window and the marked temperatures were selected after inspecting
the table. This is a consistency check. It leaves the authors' fitting
procedure undetermined. The limiting slope of the equilibrium curve
as $T$ tends to $T_c$ from below is one.

## The colour scale in Fig. 6

The [direct reading](1005_5284_fig6_comparison.csv) uses the interval
assigned to each colour by the bar. At half filling the direction fixed
by Fig. 18 improves the agreement from 98 to 106 of 110 samples.
The other four calculated values lie just above the intervals. A
contour map can lose information twice. Several nearby contours can
receive the same colour, and a narrow band near a grid vertex can be
covered by the white particle-number line.

Retain the [colour indices](published_1005_5284_fig6_palette.nc) of
the original raster, masking the white lines, text and axes. The bar
has 64 colours. Its two end bands are four pixels wide and the other
bands alternate between eight and nine. Extending the half bands
using the eight labelled ticks gives endpoints near 0 and 0.43.
Compare direct colour thresholds $b_k=0.43 k/64$, $1\le k<64$, with
thresholds obtained by first drawing contours at multiples of $0.43/n$.
For each $b_k$ take the first level at or above it, or strictly above
it. This tests the convention at a tie. As for the white lines, join
the crossings of cell edges by straight lines.

The [boundary test](1005_5284_fig6_bands_comparison.csv) uses midpoints
of neighbouring pixels that differ by one colour. A predicted contour
must come within 1.5 pixels in each coordinate. There are 1,408 such
midpoints on the scan lines nearest to the grid edges and 71,393
elsewhere. The thresholds were investigated after inspecting the map.
No subset is reserved for an independent test.

| Half-filled direction | Contours | Grid edges | Other readings |
| --- | --- | ---: | ---: |
| Pure pairing | Direct | 1,135 | 57,416 |
| Fig. 18 | Direct | 1,364 | 68,327 |
| Fig. 18 | $n=172$, at or above | 1,397 | 70,384 |
| Fig. 18 | $n=172$, strictly above | 1,398 | 70,557 |

At $n=172$ the spacing is $0.0025$. For the four discrepancies the
[pixel counts](1005_5284_fig6_patches_comparison.csv) inside the frame
are as follows. Compare the colour predicted and observed at the same
pixel, for every readable pixel of the original five-by-five patches.

| $(u/t,\mu/t)$ | Direct | Spacing $0.0025$, strictly above |
| --- | ---: | ---: |
| $(-9,4.5)$ | 18 of 20 | 17 of 20 |
| $(-5,2)$ | 23 of 25 | 25 of 25 |
| $(-2,2.5)$ | 2 of 25 | 21 of 25 |
| $(-1,1.5)$ | 0 of 20 | 20 of 20 |

With the finer grid, more than half the pixels agree in every one of
the 110 patches. Both choices give the same total, 2,261 of 2,490 pixels. The
boundary comparison favours a finer contour grid but does not determine
the plotting procedure. In particular 846 boundary readings still miss.
Of these, 228 are away from the grid edges at the two colour transitions
35 and 36. They lie near a cell in which diagonally opposite corners
are above the threshold and the other two are below it. The connectivity
of the contour segments then depends on the interpolation rule.

### Three readings of the same uniform state

The [comparison of Figs. 6, 15 and 17](1005_5284_fig6_17.csv) uses the
drawings alone. If Fig. 6 gives $B/V$ and Fig. 17 gives
$B/\langle N\rangle$ for the same state, then

$$
P_6=nP_{17},\qquad n=\langle N\rangle/V.
$$

Use the zero-curvature panel of Fig. 15 to bound $n$, assuming that the
central density equals the spatial mean. Use the mesh intervals of
Fig. 17 derived below. The row at $\mu=5$ has no cell beginning there
in Fig. 15, leaving 100 common points. The entries count intersections
of closed intervals.

| Coordinates in Fig. 17 | Relation | Agreements |
| --- | --- | ---: |
| Printed | $P_6=nP_{17}$ | 56 |
| Exchanged | $P_6=P_{17}$ | 62 |
| Exchanged | $P_6=nP_{17}$ | 98 |
| Exchanged, finer contour grid for Fig. 6 | $P_6=nP_{17}$ | 99 |

At $(u,\mu)=(-1,1.5)$ the direct colour reading gives
$P_6\le0.020099$ while $nP_{17}\ge0.020264$. The finer grid raises
the upper endpoint to $0.0225$. At $(-4,4)$ the direct reading gives
$P_6\ge0.005872$ while $nP_{17}\le0.000112$. Here the calculated
particle number is $1.614$. Suppressing pairing in Fig. 17 below two
particles would invalidate the identity for the displayed values at
this point. This cutoff is an inference from the drawing.

## The size dependence in Fig. 7

Let $g_L$ denote the calculated Gaussian energy per site at side length
$L$ and $r_L$ the published absolute relative error. If the three sizes
use a common reference energy $q$, then $g_L/q=1+\sigma_L r_L$ with
$\sigma_L\in\lbrace-1,1\rbrace$. In particular,

$$
 \frac{g_i}{g_j}=\frac{1+\sigma_i r_i}{1+\sigma_j r_j}.
$$

This necessary condition is independent of the value of $q$.
[For all eight sign choices](1005_5284_fig7_ratios.csv) the file gives
the ratio of computed energies, the ratio formed from the drawing and
their signed difference. The signs in `branch` follow $L=8,10,12$.
Increase the numerator and decrease the denominator by the corresponding
reading errors for the upper endpoint, and reverse both changes for the
lower endpoint.

If both energies are negative and the Gaussian energy is higher,
$\sigma_L=-1$. With these signs all three pairs of sizes pass at each
of $u=2,4,8,10$. Reversing all signs gives zero of three at $u=2$,
one at $u=4$ and three each at $u=8,10$. No mixed assignment passes
all three pairs at any coupling. Ratios involving the same lattice are
correlated. At $u=10$ the drawing resolves neither the sign nor the
value of the reference. The test only checks whether using a common
reference is consistent with the size dependence.

## Spin populations in Figs. 10 and 11

Section IV assumes equal numbers of up and down particles. There
are two different conditions one could impose. Write
$D=N_\uparrow-N_\downarrow$ in the basis used to measure the
correlations. The half-filled Néel determinants have
$\langle D\rangle=0$ in every direction. If they have equal
populations in every measurement, then $\langle D^2\rangle=0$ as
well. The two figures distinguish these conditions.

For each $u>0$ the [equality argument](#the-plateau-without-any-spin-hypothesis)
fixes the ground state up to a global spin rotation. Write
$s=\cos^2\theta$, where $\theta$ is the angle between the Néel vector
and the measured spin axis. Put $m=2b/u$, $w_k=\sqrt{\epsilon_k^2+b^2}$,
$\eta_r=(-1)^{r_1+r_2}$ and

$$
 f_r=\frac1V\sum_k\frac{\cos(k\cdot r)}{w_k},\qquad
 a_r=\frac1V\sum_k\frac{\epsilon_k\cos(k\cdot r)}{w_k},\qquad
 Z=\frac1V\sum_k\frac{b^2}{w_k^2}.
$$

Apply Wick's rule to the two spin densities at the origin and at
$r$. For $\mathbf n$ along the Néel vector the $0,r$ block of the
one-body projector is
$[(\delta_{0r}-a_r)I+b f_r\thinspace\mathbf n\cdot\boldsymbol\sigma]/2$.
The two Pauli matrices in the exchange term give the factor $2s-1$.
Including the contraction at coincident sites gives

$$
 C(r)=\eta_r m^2s+\delta_{0r}
 -\tfrac12\left((\delta_{0r}-a_r)^2+b^2f_r^2(2s-1)\right).
$$

In particular $C(0)=(1+m^2)/2$ is independent of direction, whereas
$C(r)$ at distinct sites generally depends on it. Since $f_r$ vanishes
on the odd sublattice and $a_r$ on the even one, summing once with
weight one and once with $\eta_r$ gives

$$
 S(0)=\langle D^2\rangle/V=Z(1-s),\qquad
 S(\pi,\pi)=1+(Vm^2-Z)s.
$$

These formulae give two ways to compare the figures.

* Fitting a single $s$ at each coupling to the 16 positions of the
  real-space path predicts all 159 readable ordinates in momentum
  space within $0.035$. Each path includes its return to the origin.
* Conversely take just the height of the peak in Fig. 11 to determine
  $s$. All 160 positions in Fig. 10 and all 150 other positions in
  Fig. 11 then agree at the precision of the drawings. This is a
  second use of the same drawings. There are ten fitted directions.

The peak at $u=10$ is above the frame in `Magnetic_Structure_final.pdf`.
There is no marker to read. Both straight segments cut the top
frame at a horizontal distance $c=0.25$ PDF point from the peak
tick. Let $h,v$ be the horizontal and vertical distances to the
neighbouring vertex from this crossing. The extrapolated height
above the frame in points is $cv/h$, with $v=203.75$ and $h=22.917$
or $22.916$. Vary each distance and the frame height by $0.13$
point and intersect the two intervals. This gives
$[80.3578,81.3764]$ after rounding outwards. For the second test
above we take the mean of the two straight-line extrapolations,
$80.86422$. Independently, the sixteen readings of Fig. 10 restrict
the peak to $[80.7832,80.9549]$.

For an interval test, each ordinate is affine in $s$. Intersect its
inverse image with $[0,1]$ and then intersect over the path. Allow
$0.13$ PDF point for a marker and its frame, plus half a unit in the
last digit of the five-place table. This gives the following outer
bounds. At every coupling neither $s=1$ nor the isotropic average
$s=1/3$ meets the joint constraints. For example, at $u=6$ the
ground state needs a variance of $D$ between $6.553$ and $6.660$.
Thus **equal mean spin populations** are compatible with the
figures. Exact equality in the measured basis is excluded. The same
determinant has equal populations in the basis along its Néel vector.

| $u/t$ | Allowed $\cos^2\theta$ | $\langle D^2\rangle$ |
| ---: | ---: | ---: |
| 1 | 0.30544 to 0.32057 | 13.170 to 13.464 |
| 2 | 0.51747 to 0.52367 | 12.841 to 13.009 |
| 3 | 0.62722 to 0.63041 | 14.800 to 14.928 |
| 4 | 0.65787 to 0.66004 | 18.019 to 18.134 |
| 5 | 0.90814 to 0.90987 | 5.695 to 5.805 |
| 6 | 0.90593 to 0.90744 | 6.553 to 6.660 |
| 7 | 0.95149 to 0.95288 | 3.604 to 3.710 |
| 8 | 0.93525 to 0.93655 | 5.125 to 5.230 |
| 9 | 0.92440 to 0.92565 | 6.250 to 6.354 |
| 10 | 0.93636 to 0.93838 | 5.337 to 5.512 |

The [calculation](spin_bounds.py) brackets the positive gap using
192-bit ball arithmetic, checks the two Fourier identities and compares
both endpoint directions with the rotated real-space determinants.
The largest difference, at the $u=2$ peak, is below
$1.15\times10^{-8}$. The comparison allows $2\times10^{-8}$ for
numerical minimization. The intervals in the table use the enclosed
gap directly. See the [axis calibration](published_1005_5284_spin_axes.csv),
[reading intervals and predictions](1005_5284_spin_predictions.csv)
and [bounds at each coupling](1005_5284_spin_intervals.csv).

## The charge plateau in Fig. 12

For $|x|\le1.5$ every even quasifree ground state on the periodic
$10\times10$ square has density one at **every** site. This fixes
seven of the nine points in the figure. The five central readings
agree. The two at $x=\pm1.5$ exclude one, even allowing for the
precision of the drawing.

Only $x=\pm2$ remain open. There a diagonal wall has strictly lower
energy than any state in which translations of the spin pattern can
be undone by global spin rotations.

The [density bounds](1005_5284_fig12_bounds.csv) treat a reading
both as a value at one site and as a spatial mean. The two
interpretations have different energy costs.

### A bound without a spatial hypothesis

Set $t=1$, $U=6$ and $V=100$. Equation (27) prints $+\mu N$ and
positive hopping. For the increasing graph take $x=-\mu$.
Multiplication by the sublattice sign reverses the hopping and
preserves the density. Up to an additive constant, the Hamiltonian is

$$
 H_x=T+6\sum_i(n_{i\uparrow}-1/2)(n_{i\downarrow}-1/2)-x(N-V).
$$

Here $T$ denotes the nearest-neighbour hopping, also used below for
its one-particle matrix. Write $\gamma$ for the one-particle density
matrix, $1+\delta_i$ for its trace at site $i$ and $\mathbf m_i$ for
its three Pauli expectations there. Let $M_i=3\mathbf m_i\cdot
\boldsymbol\sigma$, $M=\bigoplus_i M_i$, $K=T-M$ and
$d=|\mathrm{Tr}\thinspace\gamma-V|$. Wick's formula gives

$$
 \langle H_x\rangle \ge
 \mathrm{Tr}\thinspace K\gamma+\frac16\sum_i |3\mathbf m_i|^2
       +\frac32\sum_i\delta_i^2-|x|d .
 \tag{1}
$$

The omitted interaction term is $6\sum_i|\langle
c_{i\downarrow}c_{i\uparrow}\rangle|^2$. The potential estimate becomes
an equality for doping in the direction selected by $x$.

The eigenvalues of $K$ occur in pairs $\pm s_j$. Indeed, spin time
reversal followed by the sublattice sign anticommutes with $K$. At
fixed $d$, the least possible trace in (1) is minus the sum of the
largest $V-d$ values of $s_j$, using a fractional weight at the
boundary. This follows by filling the lowest levels subject to
$0\le\gamma\le I$. In particular, $d$ need not be an integer.

For a positive function $W$ of $T^2$ put $w_k=W(\epsilon_k^2)$,
where $\epsilon_k=-2(\cos k_1+\cos k_2)$. Suppose $W\ge 2c I$. For a
unit eigenvector of $K$ of eigenvalue $\pm s$,

$$
 \langle W+KW^{-1}K\rangle\ge 2\max(s,c).
$$

The bound by $2s$ is Cauchy–Schwarz. The bound by $2c$ uses the
first summand. Summing over the eigenvectors and allowing for the
$d$ omitted pairs gives

$$
 \mathrm{Tr}\thinspace K\gamma\ge
 -\tfrac14\mathrm{Tr}(W+KW^{-1}K)+cd .
$$

Spin trace removes the cross term. The spatial diagonal of $W^{-1}$
is constant. Thus, whenever $3\sum_k w_k^{-1}\le V$, the coefficient
of $\sum_i |3\mathbf m_i|^2$ in (1) is nonnegative, and

$$
 \langle H_x\rangle\ge
 -\frac12\sum_k(w_k+\epsilon_k^2/w_k)
       +(c-|x|)d+\frac32\sum_i\delta_i^2 .
 \tag{2}
$$

Put $w_k(r)=\sqrt{\epsilon_k^2+r^2}$ and let $b>0$ solve
$3\sum_k 1/w_k(b)=V$. The left side decreases strictly from infinity
to zero. Take $w_k=w_k(b)$ and $c=b/2$. The constant in (2) is

$$
 E_*=\frac{Vb^2}{6}-\sum_k w_k(b).
$$

It is attained at half filling by occupying the negative levels with
$M_i=(-1)^{i_1+i_2}b\sigma_z$. In fact $K^2=T^2+b^2I$ and the
projector $(I-K/W)/2$ has the required diagonal by the gap equation.
With outward rounding,

$$
 2.48220136876181 < b < 2.48220136876182,\qquad
 -209.269530022 < E_* < -209.2695300 .
$$

For $|x|\le b/2$, equality requires $\delta_i=0$ at every site.
For the two larger values of $|x|$, use $w_k=\max(2c,w_k(r))$ and
$\sum_i\delta_i^2\ge d^2/V$. The choices below give a bound strictly
above $E_*$ at the indicated $d$, and increasing thereafter.

| $\lvert x\rvert$ | $c$ | $r$ | Excluded $d$ |
| ---: | ---: | ---: | ---: |
| 1.5 | 1.34547 | 2.2152 | $\ge 12.54$ |
| 2 | 1.43375 | 1.368 | $\ge 42$ |

These choices affect only the inequality and keep the potential
in $H_x$ fixed. The first cutoff will improve to $d=0$ in (3a).

### A spin expectation of constant length

Suppose now that $|3\mathbf m_i|=r$ at every site. Put
$W=(T^2+r^2 I)^{1/2}$ and $D(r)=2\sqrt{16+r^2}+r$. In the preceding
trace estimate, each omitted pair gains at least

$$
 g(r)=\frac{r}{2}+\frac{r^2}{2D(r)} .
$$

To see this, for an arbitrary unit vector $v$ put $u=Mv$. Then
$\Vert u\Vert^2=r^2$ and, in the momentum basis,

$$
 \langle v,(W-r+KW^{-1}K)v\rangle
 =\sum_k \left(\frac{\Vert\epsilon_k v_k\Vert^2}{w_k(r)+r}
       +\frac{\Vert\epsilon_k v_k-u_k\Vert^2}{w_k(r)}\right)
 \ge \sum_k\frac{\Vert u_k\Vert^2}{2w_k(r)+r}\ge\frac{r^2}{D(r)} .
$$

For $r=0$ take the limit or use the free spectrum directly. Taking
the trace in (1) gives

$$
 \langle H_x\rangle\ge F(r)+(g(r)-|x|)d+\frac32\sum_i\delta_i^2,
 \qquad F(r)=Vr^2/6-\sum_k w_k(r).
$$

The gap equation gives the exact difference
$F(r)-E_*=C(r)(b^2-r^2)^2$, where

$$
 C(r)=\sum_k\frac{1}{2w_k(b)(w_k(b)+w_k(r))^2}.
$$

The function $g$ increases. For $r\le b$ one also has
$g(b)-g(r)\le a(r)(b^2-r^2)$ with
$a(r)=1/[2(b+r)]+1/[2D(b)]$. The two functions $a,C$ are decreasing.
Divide $[0,b]$ into 64 equal intervals. Using $a$ at each left
endpoint and $C$ at the right one gives $a^2/(4C)<0.01148$
throughout, and $g(b)>1.500037$. Complete the square in $b^2-r^2$.
Writing $\bar\delta=V^{-1}\sum_i\delta_i$, one obtains for every $r$

$$
 \langle H_x\rangle-E_*\ge
 (1.500037-|x|)d+0.00352d^2+
 \frac32\sum_i(\delta_i-\bar\delta)^2 .
 \tag{3}
$$

In particular the density at each site must be one at $|x|=1.5$
if the spin expectation has constant length and the state minimizes
the energy. This condition includes spin directions with no spatial
period smaller than the full lattice.

### The plateau without any spin hypothesis

At $x=\pm1.5$ we can remove the condition on the length of the spin.
In fact, for every even quasifree state,

$$
 \langle H_x\rangle-E_* \ge
 (1.500037-|x|)\thinspace d + 0.45\sum_i\delta_i^2 .
 \tag{3a}
$$

The key estimate bounds the local reduction in spin length on the
excess occupied or vacant orbitals by a quadratic expression in
the density deviations and the error in the one-particle equation. We give the details since the
coefficient $1.500037$ only just suffices for the figure.

It suffices to prove (3a) for a Slater determinant. Dropping the
anomalous part lowers the energy or leaves it unchanged. Independently
occupy the natural orbitals of the remaining density matrix with their
occupation probabilities. The expected determinant energy is the normal
Gaussian energy by Wick's rule. For this reduction keep the potential
term in the sharper linear form $-x(N-V)$ until after averaging.
Both $|N-V|$ and the sum of squared density deviations are convex.

In this proof write $\tau=\mathrm{Tr}/2$ for half the trace on the combined
site and spin space and $[A]_ i=\mathrm{Tr}(A_{ii})/2$ for the local
spin average. Conjugation by spin time reversal times the sublattice
sign is denoted by $\mathcal J$. Decompose the involution $X=2\gamma-I$
as

$$
 Y=(X-\mathcal J X)/2,\qquad R=(X+\mathcal J X)/2.
$$

Then $Y^2+R^2=I$, $YR+RY=0$, $Y_{ii}=\mathbf m_i\cdot\boldsymbol\sigma$
and $R_{ii}=\delta_i I_2$. With $W=(T^2+b^2I)^{1/2}$, the gap equation
gives $(W^{-1})_{ii}=I_2/3$. Completing the square gives

$$
 \langle H_x\rangle-E_*+x(N-V)
 =\tfrac12\tau(WR^2)+
   \tfrac12\tau((K+WY)^\dagger W^{-1}(K+WY))
   +\tfrac32\sum_i\delta_i^2 .
 \tag{3b}
$$

Indeed $\tau(KR)=0$ since $\mathcal J K=-K$ and the trace of
the product of two Hermitian matrices is real. The cross term is
thus $\tau(KY)=\mathrm{Tr}\thinspace K\gamma$. Finally $\tau(MW^{-1}M)=\tau(M^2)/3$ cancels the spin term after
completing the square.

Choose $s=\pm1$ so $s\tau(R)=d$, and let $P$ project onto the eigenvalue
one of $sR$. The eigenvalues of $R$ strictly between $-1$ and $1$
cancel in the trace, since $Y$ exchanges opposite eigenspaces and
is invertible on their sum. Thus $\tau(P)\ge d$ and $YP=0$. Put

$$
 p_i=[P]_i,\qquad t_i=[R^2-P]_i,\qquad Z=K(I-P)+WY,\qquad
 \ell^2=\tau(Z^\dagger W^{-1}Z).
$$

Cauchy–Schwarz on the complement of $P$ gives
$(s\delta_i-p_i)^2\le(1-p_i)t_i$.
Apply the estimate preceding (3) with $r=b$ to unit vectors in the
range of $P$. The lower bound retains $\Vert Mv\Vert^2$
in place of $b^2$ since $M$ is now arbitrary. With $D=D(b)$ and
$B_i=b^2-|3\mathbf m_i|^2$, the right hand side of (3b) is at least

$$
 g(b)d+\frac b2\sum_i t_i +\frac{\ell^2}{2}
    +\frac32\sum_i\delta_i^2-\frac{\sum_i p_i B_i}{2D}.
 \tag{3c}
$$

We bound the last term. The spin trace of $W^2-K^2$ leaves precisely
the diagonal matrix with entries $B_i$, because every block of
$TM+MT$ is traceless. Expanding $K(I-P)=Z-WY$ gives

$$
 W^2-K^2=WR^2W-KPK-ZZ^\dagger+WY Z^\dagger+Z Y W .
 \tag{3d}
$$

Write $P_0=\mathrm{diag}(p_i)$, acting identically on both spins, and
$F_0=9W^{-1}P_0W^{-1}$. Its diagonal is $p_i+q_i$, where, using the
scalar spatial entries of $W^{-1}$,

$$
 q_i=9\sum_{j\ne i}|(W^{-1})_{ij}|^2p_j,\qquad
 c=\frac9V\sum_k w_k(b)^{-2}-1 < 0.035 .
$$

The nonnegative matrix taking $p$ to $q$ has constant row and column
sums $c$. Hence $\Vert q\Vert_2\le c\Vert p\Vert_2$ and $\Vert q\Vert_\infty\le c$.
Trace (3d) against $F_0$, dropping the two nonpositive terms, to get

$$
 \sum_i (p_i+q_i) B_i
 \le 9\sum_i p_i(p_i+t_i) + 2\sqrt{27}\thinspace\Vert p\Vert_2\ell .
$$

For the cross term use Cauchy–Schwarz with $W^{-1/2}Z$ and
$W^{1/2}F_0WY=9W^{-1/2}P_0Y$. The latter has squared norm at most
$81\tau(P_0 W^{-1}P_0)=27\sum_i p_i^2$ since $Y^2\le I$.

To subtract the contribution of $q$ without assuming $B_i\ge0$,
trace (3d) against $-\mathrm{diag}(q_i)$. Put $w=\sqrt{16+b^2}$.
This gives

$$
 -\sum_i q_i B_i \le
 49 c\Vert p\Vert_2^2 + cw\ell^2+2cw^{3/2}\Vert p\Vert_2\ell .
$$

For the first term use
$[KPK]_ i^{1/2}\le3\sqrt{p_i}+\sum_{j\sim i}\sqrt{p_j}$
by the triangle inequality for the two columns at $i$ of $PK$.
Here $|\mathbf m_i|\le1$ because the two eigenvalues of
$\gamma_{ii}$ lie in $[0,1]$. Taking the spatial $\ell^4$ norm and using the four translations gives
$\Vert([KPK]_i)_i\Vert_2\le49\Vert p\Vert_2$. The remaining terms use
$\Vert W\Vert\le w$, $\Vert Y\Vert\le1$ and Cauchy–Schwarz as above.

Adding the two estimates and dividing by $2D$ bounds the subtraction
in (3c) by

$$
 0.452\Vert p\Vert_2^2+0.38\sum_i p_it_i+
 0.47\Vert p\Vert_2\ell+0.007\ell^2 .
$$

Since $b/2-0.38p_i\ge1.24(1-p_i)$, the terms with $t_i$ pay for
$1.24\Vert s\delta-p\Vert_2^2$. The loss after minimizing over
$\ell$ is at most $(0.452+0.47^2/(4\cdot0.49))\Vert p\Vert_2^2$.
This coefficient is less than $1.24\cdot1.05/(1.24+1.05)$, so
$1.24\Vert s\delta-p\Vert_2^2+1.05\Vert\delta\Vert_2^2$ covers it by completing
the square. The remaining $0.45\Vert\delta\Vert_2^2$ gives (3a).

The [calculation](density_bounds.py) checks these constants with
outward rounding. At the nominal $x=-1.5,1.5$, respectively, a **single**
site in the reported density interval costs at least $0.00070t$
and $0.00285t$ above the minimum. If the reported value is a spatial
mean the costs are at least $0.070t$ and $0.285t$. These statements
concern optimal states at the indicated potentials. An imaginary-time
trajectory may remain in a sector of fixed particle number.

For a determinant the integer $d$ satisfies
$\sum_i\delta_i^2\ge d^2/V\ge d/V$. Thus the preceding proof,
retaining $g(b)>1.500037$ before rounding, gives **strict** excess
at $d>0$ whenever $|x|\le 1.504537$. At $d=0$ equality still
requires $\delta_i=0$ everywhere. In the mixture used above, every
determinant of positive probability must therefore have $N=100$.
Independence gives $\mathrm{Var}(N)=\mathrm{Tr}(\gamma-\gamma^2)=0$,
so $\gamma$ is a projector. Positivity of the generalized density
matrix and its complement then force the anomalous block to vanish.

We can also identify the minimizers. Equality in (3b) implies
$R=0$ and $K=-WY$. Thus $Y^2=I$ and $K^2=KK^\dagger=W^2$.
Comparing the diagonal and nearest-neighbour blocks gives
$M_i^2=b^2 I$ and $M_i+M_j=0$ on every bond. The square is connected,
so the minimizers are precisely the globally rotated Néel determinants.

For the half-filled ground states in Figs. 10 and 11 the same
classification works at each positive $U$. In (3b) replace
$3$ by $U/2$ in $M$ and $3/2$ by $U/4$ in the charge term. Use
$E_*=Vb^2/U-\sum_k w_k(b)$ and solve
$(U/2)\sum_k 1/w_k(b)=V$. The periodic $10\times10$ square has
zero kinetic levels, so the positive root exists. At $x=0$ the charge term,
the square in (3b) and $\tau(WR^2)$ force equality only for the Néel determinants
just described. Thus fitting a direction in Fig. 10 exhausts the
orientation freedom of a Gaussian minimizer.

The [horizontal coordinates](published_1005_5284_fig12_abscissae.csv) of the two Fig. 12 markers
before rounding to half-steps are $-1.500720$ and $1.499754$, to six
decimals. The allowance of $0.13$ PDF point amounts to less than
$0.001498$ on this axis. Both intervals lie in $|x|<1.502218$.
There one can use just $0.22\sum_i\delta_i^2\ge0.0022d$ for each
determinant and retain $0.23\sum_i\delta_i^2$ after averaging.
This gives a positive cost even with both coordinates uncertain.

### Translations and spin rotations

Suppose that each unit translation acts on the spin pattern by a
single rotation, independent of the site. No condition on the
translation of the **charge** is needed. There are two possibilities.

* If the rotations have a common axis, then, after a global spin
  rotation, the field is
  $(r\cos(q\cdot i),r\sin(q\cdot i),z)$.
  Here and below a field denotes the coefficient of the Pauli
  matrices in $M_i$. The two eigenvalues for each momentum are

$$
 \frac{\epsilon_k+\epsilon_{k+q}}2\ \pm
 \sqrt{\left(\frac{\epsilon_k-\epsilon_{k+q}}2-z\right)^2+r^2}.
$$

* Otherwise the rotations are half turns about perpendicular axes.
  In suitable coordinates the field is
  $(a(-1)^{i_2},b'(-1)^{i_1},c'(-1)^{i_1+i_2})$.
  Put $X=4\cos^2 k_1$, $Y=4\cos^2 k_2$. In each four-momentum block
  the two squared eigenvalues are

$$
 X+Y+a^2+{b'}^2+{c'}^2
  \ \pm 2\sqrt{XY+Xa^2+Y{b'}^2}.
$$

  Each sign of each square root occurs twice. Indeed the three
  nonscalar terms of $K^2$ anticommute. They couple the two sublattice
  indices and spin, with squared coefficients $4XY$, $4Xa^2$ and
  $4Y{b'}^2$. The spectrum has both signs by sublattice and spin
  reversal, since $k$ and $-k$ have the same cosines.

For completeness, if the pattern spans at least two directions,
the two orders of unit translation agree on two independent vectors.
The corresponding rotations commute in $\mathrm{SO}(3)$, and each
tenth power is the identity. A rotation other than a half turn has
a unique oriented axis when it is nontrivial. A commuting pair thus
has a common axis or consists of two half turns about perpendicular
axes. A collinear pattern is constant up to the two signs of unit
translation and is already included in the first case. Square
symmetries reduce $q$ to $(2\pi/10)(i,j)$, $0\le j\le i\le5$.
Global rotations and spin reversal allow nonnegative amplitudes.

For given fields let $B_d$ be the sum of the $100-d$ lowest
eigenvalues of $K$, with the last occupancy fractional if necessary.
In either case bound (1) at $|x|=2$ by

$$
 B_d+\frac{100}6\Vert p\Vert^2+\frac{3d^2}{200}-2d
 +\frac32\sum_i(\delta_i-\bar\delta)^2,
 \tag{4}
$$

where $p=(r,z)$ or $(a,b',c')$. Every amplitude lies in $[0,3]$.
For fixed $d$ the function $B_d$ is concave in $p$, as the minimum of
linear spectral expectations of an affine matrix. Its value inside a
grid cell is bounded below by the interpolation of the vertex values.
Only the squared norm can lose anything on interpolation. With spacing
$1/8$ the loss is at most $100\dim(p)/(6\cdot4\cdot8^2)$.

The [2,200 bounds](1005_5284_fig12_symmetry.csv) cover the 21 wave
vectors and the orthogonal case at every integer $1\le d\le100$.
The table gives lower bounds on the first four terms of (4) minus
$E_*$, before and after the interpolation loss. For each of these
integers the result is greater than $d/20+3/200$. On $[j,j+1]$
the spectral sum is affine at fixed field. The quadratic term in $d$
loses only $3(d-j)(j+1-d)/200$. At $d=0$ use (2), or its proof
with $M$ prescribed independently of $\gamma$. Interpolating from
zero to one therefore works as well. In the whole class, for
$|x|\le2$,

$$
 \langle H_x\rangle-E_* \ge
 (2-|x|+1/20)d+\frac32\sum_i(\delta_i-\bar\delta)^2 .
 \tag{5}
$$

For a single site with $|\delta_i|\ge y$ the last term is at least
$(50/33)\max(y-d/100,0)^2$. Minimizing this expression together
with the first term of (5) gives a cost of at least $(50/33)y^2$
since $0\le y\le1$. For a mean density reading one instead restricts
$d$ to the observed interval and uses the neighbouring integer bounds.
For example, at $x=-2$ the two lower bounds above $E_*$ are $0.10203$
and $1.64128$, respectively. Applying the same single-site test to
(3) at $x=-1.5,1.5$ gives $0.00228$ and $0.00923$, respectively.

### A lower competing state

There is a strict counterexample to (5) without its rotation hypothesis.
At $x=-2$ the [80-particle determinant](1305_4577_determinant_bounds.csv)
with a diagonal wall has unshifted energy at most $-79.32675735982762$.
With the shifts in $H_x$ its energy is at most

$$
 -79.32675735982762-3(80)+150+2(80-100)
 < -209.32675 < E_*-0.05722 .
$$

The particle–hole transform gives the same conclusion at $x=2$.
Thus **no** spin pattern covariant under translations up to global
spin rotations can minimize at either endpoint. This does not select
the diagonal wall as the unrestricted minimizer.

The comparison persists over an interval of potentials. Inequality
(5) holds also for $|x|>2$ by merely changing the linear term in $d$.
Thus the minimum within the rotation class equals $E_\ast$ for
$|x|\le 2.05$. The wall gains $20$ units of energy for a unit increase
of $|x|$. It beats $E_\ast$ as soon as $|x|\ge1.997139$. Throughout
$1.997139\le |x|\le2.05$ every unrestricted minimizer therefore
breaks the combined translation and spin symmetry.

There is also a quantitative statement. Replace $\mathbf m_i$ in
the field and quadratic term of (1) by an arbitrary trial pattern
$\mathbf v_i$. Completing the square subtracts precisely
$\tfrac32\sum_i|\mathbf m_i-\mathbf v_i|^2$ from the right hand side.
Thus a lower bound $E_\ast+B$ in a class of trial patterns and a state
of energy at most $E_\ast-A$ give

$$
 \inf_{\mathbf v}
 \left(\frac1{100}\sum_i|\mathbf m_i-\mathbf v_i|^2\right)^{1/2}
 \ge \sqrt{(A+B)/150}
$$

for any minimizer, with the same charge constraints as in the lower
bound. For example, at $|x|=2$ one can take $A=0.05722$ and $B=0$.
The distance from every pattern covariant under translations up to
spin rotations is at least $0.01953$ in the Pauli convention.
Conditioning on the reported density as a local value increases this
to $0.03258$ and as a spatial mean to $0.10641$.

The [calculation](density_bounds.py) uses 192-bit real balls for the
gap equation and the inequalities in (2), (3) and (3a). For (4), replace
each one-dimensional dispersion by an integer multiple of $1/10000$
using the golden ratio. Its error is at most $1/10000$, so subtract
$2/10000$ per occupied orbital by the eigenvalue perturbation bound.
Integer squaring checks both ends of each square-root enclosure.
As a check of (3b), use a Néel determinant with complex spin orbitals.
Rotate a single spin locally and remove or add a particle. The identity
holds on all three determinants to $10^{-10}t$ and fails the control
in which the sublattice sign is omitted. An independent site-space
diagonalization checks the two spectra and detects a missing staggered
sign. The [saved orbitals](1305_4577_determinants.nc)
are normalized with the polar factor for the interval evaluation
of the wall energy. To repeat all these checks, install
`gaussianx[benchmarks,certify]` and run

```sh
python benchmarks/kraus_hubbard/density_bounds.py
```

## Magnetization and temperature steps in Fig. 13

Equation (29) uses $A(r)=\langle n_{0\uparrow}n_{r\downarrow}\rangle$.
Take a two-sublattice Gaussian state at half filling, with staggered
moment $m\ge0$ and projection $z$ of its direction on the measured
axis. The [density formula](../../src/gaussianx/models/hubbard_equilibrium.py)
gives

$$
 A(0)=\frac{1-m^2}{4},\qquad A(r)=\frac{(1+mz)^2}{4}
 \quad\text{for odd separation }r.
$$

At the stated size a separation of ten sites along an axis is zero
modulo the period. If $d$ is the separation, this implies
$A(10)\le1/4$. The [surface](published_1005_5284_fig13.csv) violates
this bound at 78 of 100 inverse temperatures. If $d$ is a one-based
site index, $d=1$ gives $A(0)$ and $d=2,4,6,8,10$ give the odd
separations. At each inverse temperature the local reading then
bounds $m$, and the other five bound $mz$. With one direction for
the whole surface these constraints give
$0.96668<z<0.97007$. This is independent of the direction from the
ground state and of the number of updates.

### A bound from two consecutive temperatures

Use units $t=1$. At fixed $\beta$ the Gibbs update on the staggered
moment is the scalar map

$$
 F_\beta(m)=\frac bV\sum_k\frac{\tanh(\beta w_k/2)}{w_k},
 \qquad b=um/2,\qquad w_k=\sqrt{\epsilon_k^2+b^2}.
$$

It is increasing, since both $b/w_k$ and $\tanh(\beta w_k/2)$
increase with $b$. The ratio $F_\beta(m)/m$ decreases for $m>0$,
since $\tanh(x)/x$ decreases. In particular, if a reading gives
$m\in[a,b']$ with $F_\beta(a)<a$, no positive fixed point lies in
that interval.

For example, at $u=10$ the local readings alone give

| $\beta$ | $m$ |
| ---: | ---: |
| 0.39 | 0.31800 to 0.32618 |
| 0.38 | 0.28167 to 0.29086 |

Starting anywhere in the first interval, one update at $\beta=0.38$
gives a moment between $0.28117$ and $0.28799$. Two give at most
$0.25590$, and further updates can only reduce the upper bound.
Zero updates cannot explain the change either. Thus any undamped
continuation through these two points must take exactly one update
here. The conclusion is conditional on this iteration. The authors’
program remains unknown.

The [interval tests](1005_5284_fig13_updates.csv) give the following
counts at $\beta=1.00,0.99,\ldots,0.01$. They test the scalar update
from the previous temperature. No initial moment is assumed at
$\beta=1$.

| Information used | Fixed point excluded | Change required | Exactly one update required |
| --- | ---: | ---: | ---: |
| Local density product | 46 | 46 | 36 |
| Also the five odd separations with a common axis | 55 | 54 | 45 |

At $\beta=0.38$ the local interval alone implies a gap residual
of at least $0.15568t$. Indeed $m-F_\beta(m)$ is increasing when
$F_\beta(m)/m<1$, and the gap equals $5m$. A single update from
the preceding temperature at each step reproduces all 1,000
[vertices](1005_5284_fig13_comparison.csv) when initialized with
the ground-state gap. The maximum absolute error is below $0.000400$
for the direction from Fig. 10 and $0.000508$ using only the peak
estimate from Fig. 11, taking $z$ positive in both cases. The maximum
gap residual is $0.15835t$ or less. Agreement with the surface at this
precision leaves the self-consistency equation unsatisfied.

### The critical exponent after Eq. (29)

The text quotes $\alpha\simeq1.3$ to $1.4$ for the $8\times8$ and
$10\times10$ lattices at $u=10$. The unshifted $A(1)$ tends to $1/4$,
so it does not vanish at the transition. At equilibrium the equation
$F_\beta(m)/m=1$ is smooth in $m^2$ there. Its $\beta$ derivative is
strictly positive and its derivative in $m^2$ strictly negative, also
at zero kinetic energy by the Taylor series of $\tanh$. Thus $m^2$
vanishes linearly in $T_c-T$. For a fixed origin and $z\ne0$ the
leading power of $|A(1)-1/4|$ is $1/2$. Averaging over the two
sublattices cancels the term linear in $m$ and gives power one.
Both predictions assume a direction independent of temperature.

In [logarithmic fits](1005_5284_magnetic_exponents.csv) at twelve
geometrically spaced values of $1-T/T_c$ from $10^{-5}$ to $10^{-3}$,
the slopes are $0.50458$ at a majority-spin origin with $z=1$ and
$0.99985$ after averaging, on both sizes to the digits given.
At the first fifteen offsets $\beta-\beta_c=0.01,\ldots,0.15$,
they are $0.53764$ and $0.90560$. The [fits](1005_5284_critical_windows.csv)
use the gap for the attractive model at $u=-10$ by particle–hole
symmetry. The original background subtraction and fit window are
unspecified.

## Spin direction and particle fluctuations in Fig. 14

The two curves provide a check independent of the temperature dependence
of the magnetic order. Let $m$ be the staggered magnetization, normalized
to be one for a fully polarized sublattice. Let $z$ be the projection of
its direction at site 1 on the measurement axis. The positive values of
$u$ and the surrounding text specify repulsion, although the caption
says attraction. For the half-filled two-sublattice Gaussian states,

$$
A_{1,2}=\frac{(1+mz)^2}{4},\qquad O_M=\frac{1-m^2}{2}.
$$

Indeed the two indicated occupations both have mean $(1+mz)/2$.
The spin-dependent part of the one-body density matrix is even in the
hopping dispersion and therefore vanishes between opposite sublattices.
There is no opposite-spin exchange term on this bond. At a single site
the two natural occupations are $(1\pm m)/2$, giving the second identity.
Averaging over the origin of the bond would give $(1+m^2z^2)/4$ instead.

The [two paths](published_1005_5284_fig14_vertices.csv) in `Mott_AF.pdf`
retain 492 common abscissae. At each one, the ordinate intervals constrain
$z$ by $2\sqrt{A_{1,2}}-1=z\sqrt{1-2O_M}$. Intersecting these constraints
gives the [following ranges](1005_5284_fig14_directions.csv). The last
column uses only $A_{1,2}$ at $\beta t=0.4$ and the calculated $m$ there.

| $u/t$ | Common abscissae | Allowed $z$ | $z$ from the endpoint |
| ---: | ---: | ---: | ---: |
| 25 | 189 | 0.36371 to 0.36580 | 0.36479 |
| 50 | 127 | 0.32672 to 0.32870 | 0.32778 |
| 75 | 92 | 0.30760 to 0.30957 | 0.30851 |
| 100 | 84 | 0.29613 to 0.29811 | 0.29671 |

Each surviving vertex is within 0.13 PDF point of the inferred grid
$\beta t=j/1000$, $1\le j\le400$. Compare the ordinates at these grid
points using the same coordinate tolerance and the endpoint directions.
The last two rows below use a change of iteration count. Starting from
the ground state, take 200 Gibbs updates at each successive temperature
through the first point with $\beta\le\beta_c$. Thereafter take one
update at each point, as for the surface in Fig. 13.

| [Calculation](1005_5284_fig14_vertices.csv) | $A_{1,2}$ of 664 | $O_M$ of 683 |
| --- | ---: | ---: |
| Stationary solution | 618 | 667 |
| One update | 436 | 407 |
| 100 updates | 615 | 665 |
| 200 updates | 624 | 671 |
| Change at all four couplings | 643 | 682 |
| Change only at 50, 75 and 100 | 664 | 683 |

The choice in the last row was made after inspecting $A_{1,2}$.
The same choice then predicts $O_M$, which is independent of $z$.
Neither the iteration counts nor the switch are specified in the paper.
For example, at $u/t=100$ and $\beta t=0.036$ the drawing gives
$A_{1,2}=0.258735\pm0.000737$ and $O_M=0.498113\pm0.000737$.
The last row gives $0.258872$ and $0.498243$, with a gap residual of
$0.30008t$. At equilibrium the values are $1/4$ and $1/2$. Thus the
tail visible in the insets can arise from incomplete iteration. It gives
no evidence for an additional equilibrium phase.

### Bounds on the change of iteration count

Use a common direction for each coupling. From the two kinds of
vertices and the allowed projections in the first table, bound the
moment at each measured temperature. Write $[c,d]$ for its interval
at the preceding temperature and $[a,b]$ at the current one. Let
$F=F_\beta$ be the [Gibbs update](#a-bound-from-two-consecutive-temperatures).
If $c>b$ then $F(c)<c$ is necessary. Since $F$ increases and $F(m)/m$
decreases,

$$
 c\left(\frac{F(c)}{c}\right)^k\le F^k(c)\le b.
$$

The first inequality follows by bounding each ratio of successive
iterates from below by the first one. Similarly if $0<F(a)<a$,
a necessary condition is $a\le d(F(a)/a)^k$.
The [consecutive readings](1005_5284_fig14_updates.csv) give

| $u$ | $\beta$ | Lower bound on updates | Upper bound on updates |
| ---: | ---: | ---: | ---: |
| 25 | 0.160 | 139 | 284 |
| 50 | 0.080 | 85 | 389 |
| 75 | 0.053 | 95 | 277 |
| 100 | 0.040 | 51 | 585 |

On the warmer side, $\tanh(x)\le x$ implies
$F_\beta(m)\le(u\beta/4)m$. Put $\beta_j=j/1000$. Between indices
$j$ and $i<j$, if $u\beta_{j-1}<4$ and each mesh point receives
at least two updates, then

$$
 m_i \le m_j \prod_{\ell=i}^{j-1}(u\beta_\ell/4)^2 .
$$

Three examples from the [bounds between temperatures](1005_5284_fig14_counts.csv)
show why a constant count cannot work at the three largest couplings.

| $u$ | Start $\beta_j$ | End $\beta_i$ | Upper bound with at least two steps | Lower bound from the drawing |
| ---: | ---: | ---: | ---: | ---: |
| 50 | 0.080 | 0.064 | 0.00163 | 0.00554 |
| 75 | 0.052 | 0.042 | 0.00191 | 0.00286 |
| 100 | 0.040 | 0.030 | 0.00398 | 0.01245 |

Thus, among positive integer counts, at least one of the intervening
temperatures must have just one step in each example. This conclusion
uses only the drawings and the undamped scalar update. Assume now
the switch described above, with no switch at $u=25$, and fix each
direction by the vertex at $\beta=0.4$. The common count before the
switch can be any integer from 184 to 218. Both ends satisfy every
ordinate interval. At $u=75$ a count of 183 gives too large an
$A_{1,2}$ at $\beta=0.052$ and 219 gives too small a value at
$\beta=0.053$. The same monotonicity argument as in Fig. 5 extends
these [endpoint checks](1005_5284_fig14_limits.csv) to the whole
range, since $A_{1,2}$ increases with $m$ and $O_M$ decreases.

Run the following checks after extracting the readings. The step
bounds use the nominal mesh and the recorded vertical allowances.
The finite-count comparisons use double precision. The inequalities
on the measured moments and their updates use 192-bit real balls.

```sh
python benchmarks/kraus_hubbard/spin_bounds.py
python benchmarks/kraus_hubbard/thermal_steps.py
```

## The two attractive density discrepancies in Fig. 15

Read each coloured cell at its lower left corner. This convention
gives [798 agreements in the 800 attractive cells](1005_5284_fig15_comparison.csv).
The two exceptions lie on the same line $\mu=-u/2-1$. Neither cell
can be explained by changing the corner at which it is sampled.

For the three open traps and $u=-10,-9,\ldots,-1$ on this line,
the [interval calculation](1005_5284_map_bounds.csv) encloses the
global Gaussian minimum as in Fig. 18 below. The error in the mean
density of the central four sites is at most $5.56\times10^{-10}$.
The width of the pairing interval is below $3.8\times10^{-11}$.
The values below are rounded to six decimal places.

| $u$ | $V_t$ | $\mu$ | Central density | Fig. 15 | $B/\langle N\rangle$ | Fig. 17 at $(u,\mu)$ | Fig. 17 at $(-2\mu,-u/2)$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| −8 | 0.05 | 3 | 1.925530 | [1.96875, 2] | 0.226467 | [0.765625, 0.79125] | [0.203125, 0.244375] |
| −9 | 0.10 | 3.5 | 1.946549 | [1.96875, 2] | 0.224833 | [0, 0.025625] | [0.203125, 0.22875] |

The two intervals in Fig. 15 exclude the predictions even at the
minimum. The origin of the difference remains open. On the same line
the pairing map has 27 readings, since $\mu=-0.5$ at $u=-1$ is outside
Fig. 17. The printed axes give 4 agreements. Exchanging the scaled axes
gives 27. The line and the exchange were chosen after inspecting the
figures. These counts are a check of that interpretation.

Install the `certify` extra. The first command computes the line.
The second checks one point from the [stored fields](data_1005/map_fields.nc).

```sh
python benchmarks/kraus_hubbard/trap_bounds.py --maps
python benchmarks/kraus_hubbard/trap_bounds.py --maps --verify-run 7884853e07
```

At $u=-10$, $V_t=0.25$ the initial 12,000 steps left a residual of
$7.08\times10^{-8}$ and failed the interval test. Raising the cap
to 60,000 gave convergence at step 33,664. The derivative norm on
the enclosing ball is at most $0.999173$. All thirty trials in the
table passed both the convergence and interval tests.

## Pairing contours in Fig. 17

The [particle contours](1005_5284_fig17_particles_comparison.csv)
test the coordinates without using any pairing values. Of the 187
vertices at $N=50,100,150$, nine agree at the printed coordinates.
All 187 agree after the exchange $(u,\mu)\mapsto(-2\mu,-u/2)$.
This leaves the question of the height of each pairing contour.

The plot uses 64 colours. The initial sequence is consistent with
levels $j/100$ and palette indices $\min(63,\lfloor 64j/100\rfloor)$,
with $j$ replaced by $j-1$ for the interior of a hole. The colour and
orientation leave two choices for 340 of the 482 paths. Along any mesh
edge the interpolant is linear. Thus consecutive crossings on that edge
must differ by one level. Imposing this condition for pairs with
disjoint coordinate intervals fixes the height of every path. The
first 48 heights in each panel are then $0.01,\ldots,0.48$ in order.
The remaining crossings also occur in consecutive order.

The [5,792 vertices](published_1005_5284_fig17_boundaries.csv) are
distinct within each path. We omit vertices within $0.02$ grid units
of the frame where a polygon can be closed by clipping. The
[vertex test](1005_5284_fig17_boundaries_comparison.csv) asks whether
bilinear interpolation attains the level in a rectangle of half-width
$0.13$ PDF points in each coordinate. Split the rectangle at mesh lines.
On each piece the extrema occur at the corners. The last column also
requires the level to be attained on a mesh line.

| Coordinates and display | Colours (484) | Mesh intervals (484) | Rectangles (5,792) | On mesh lines (5,792) |
|---|---:|---:|---:|---:|
| Printed | 229 | 208 | 80 | 53 |
| Exchanged | 465 | 434 | 4,203 | 4,081 |
| Also use the direction from Fig. 18 at uniform half filling | 473 | 443 | 4,534 | 4,445 |
| Also display zero below two particles | 484 | 454 | 5,501 | 5,415 |

The last two rows use the central estimate of the direction for the
vertex test and propagate its reading interval for the two tests at
mesh points. The last row is a fit. The [colour readings](1005_5284_fig17_comparison.csv)
alone allow any cutoff between $1.958$ and $2.099$ particles.
The figure in the reproduction shows the second row, retaining all
predicted pairing values. Crosses mark the 50 misses in the mesh test.

### Recovering intervals at the mesh points

Let $P$ denote pairing per particle. If a rising crossing of height $a$
lies between $s$ and $t$ on the edge from $i$ to $j$, then

$$
 (1-s)P_i+sP_j\le a\le (1-t)P_i+tP_j.
$$

Reverse the inequalities for a falling crossing. The order of the
heights fixes the direction. At an isolated crossing use the edge only
when a colour bound fixes the direction. Discard vertices compatible
with both a horizontal and a vertical edge. This gives 5,706 crossings.
Intersect all these inequalities with the colour intervals in each
panel and minimize and maximize each ordinate separately. The
[projected intervals](published_1005_5284_fig17_mesh.csv) include
$10^{-8}$ for numerical optimization before clipping to the colour
bounds. They are conditional on the plotting conventions. A pointwise
agreement need not extend to a single interpolant on the whole panel.

On the line chosen in Fig. 15 the [comparison](1005_5284_fig17_mesh_comparison.csv)
now gives 23 agreements in 27 tests at the exchanged coordinates.
The four exceptions are as follows. The last two columns are rounded.

| $u$ | $V_t$ | $\mu$ | Gaussian minimum, $P$ | Fig. 17 |
|---:|---:|---:|---:|---:|
| −10 | 0.05 | 4 | 0.196856 | [0.189963, 0.193918] |
| −9 | 0.05 | 3.5 | 0.212485 | [0.205673, 0.207944] |
| −8 | 0.05 | 3 | 0.226467 | [0.218811, 0.220802] |
| −9 | 0.10 | 3.5 | 0.224833 | [0.212955, 0.214417] |

The last two points also disagree in density. At each point, all
[twelve imaginary-time trajectories](1005_5284_fig17_starts.csv)
reached residual $10^{-8}$ or less. Three reached the minimum energy
to within $10^{-10}t$. The other nine gave $P\le0.20750$ and
$P\le0.18522$ respectively. The mean density of the central four
sites agrees in two and nine trials respectively. The density of one
fixed central site agrees in three and six. None of the 24 trials
accounts for both observables. This test does not exhaust the stationary
states.

### A free-particle obstruction

Two of the discrepancies admit a direct test at $u=0$. On the first
vertical edge above the frame, let the two outermost crossings have
heights $a>b$ at distances $s<t$ from the frame. The intercept is
$a+(a-b)s/(t-s)$. Taking the smallest $s$ and the largest $t$ allowed
by the coordinate intervals gives the following lower bounds $p$.
The [calculation](1005_5284_fig17_free.csv) uses the exchanged axes.
No fitted display cutoff or many-body solver enters this test.

| $V_t$ | $\mu$ | $a,b$ | $s$ at least | $t$ at most | $p$ | $N_0$ | Excess energy at least |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 1 | 0.02, 0.01 | 0.09767 | 0.57091 | 0.0220 | 24 | $0.0043807t$ |
| 0.25 | 0.5 | 0.03, 0.01 | 0.03226 | 0.72353 | 0.0309 | 12 | $0.0067283t$ |

Write $\epsilon_i$ for the one-particle energies including the potential
in Eq. (31). In each case $N_0$ modes including spin have negative
energy. None has zero energy. In fact $\min_{i,j}|\epsilon_i+\epsilon_j|$
exceeds $0.00544t$ and $0.00603t$ respectively. Thus every stationary
state has $F=0$, since $(\epsilon_i+\epsilon_j)F_{ij}=0$. To check the
gaps, [free_shell.py](free_shell.py) splits the square into two identical
open chains with potential $\mu/2+V_t(x-5.5)^2$. It checks opposite
signs of the characteristic polynomial at the ends of ten disjoint
intervals of width $2\times10^{-11}t$, using integer arithmetic, and
adds the resulting intervals.

Here is a sharp bound on the total energy at $P\ge p$. Put
$\sigma_i=\mathrm{sgn}(\epsilon_i)$ and let $d_i$ be the occupation
of a positive mode or the vacancy of a negative one. Positivity of
the generalized one-particle density and its complement gives
$FF^\dagger\le\gamma-\gamma^2$, where $\gamma$ is the ordinary density
matrix. Consequently

$$
 E-E_0=\sum_i|\epsilon_i|d_i,\qquad
 p N_0\le \sum_i d_i(1-p\sigma_i-d_i).
$$

The first empty shell consists of four modes of energy $g$.
Let $q$ be the smaller root of $4q(1-p-q)=pN_0$.
With $\lambda=g/(1-p-2q)$ the minimum over $0\le d\le1$ of

$$
 |\epsilon_i|d-\lambda d(1-p\sigma_i-d)
$$

occurs at $q$ on this shell and at zero elsewhere. The latter follows
from the checked inequality $|\epsilon_i|>\lambda(1+p)$ off the shell.
Summation gives $E-E_0\ge4gq$. Filling the negative modes and pairing
opposite spins independently on the shell with occupation $q$ attains
equality.

Choosing the occupation instead from the midpoint of each mesh interval
gives $P=0.022420,0.031314$. The corresponding central densities are
$0.611035,0.638415$, both inside the Fig. 15 intervals. The second
ground-state density, $0.605000$, is outside $[0.625,0.65625]$.
These paired examples are nonstationary. The figure alone cannot
identify a stopping rule.

## The Gaussian minimum in Fig. 18

The wording in Sec. V suggests adjusting the potential by inspection of
Fig. 15. The exact values used in Fig. 18 are unknown. For each of the
30 attractive points with nonzero curvature compare four settings.

| Potential in the unshifted Hamiltonian | Readings within the drawing interval |
|---|---:|
| $\mu=-u/2$ | 27 |
| Set the mean density of the four central sites to one | 2 |
| $\mu=-u/2-0.1$ | 4 |
| $\mu=-u/2+0.1$ | 2 |

The [120 bounds](1005_5284_trap_bounds.csv) are for the **global** Gaussian
minimum at the decimal potential in each row. The [proof](../../docs/user_guide/hubbard_trap.ipynb)
combines interval bounds on the spectral projector with the convexity
theorem of [Bach, Lieb and Solovej](https://arxiv.org/pdf/cond-mat/9312044).
The pairing intervals have width less than $4.7\times10^{-10}$. In the
second row the potential was first selected in floating point. At the
resulting fixed potential the central density differs from one by at most
$6.2\times10^{-11}$. No constraint on the total particle number is imposed.
In the first row the lowest energy among three independent imaginary-time
solutions agrees with the self-consistent energy to $7\times10^{-13}$ at
all 30 points. All 90 descents met their stopping criterion. Five ended
at higher energies.

Two discrepancies in the tightest trap suggest a test. Starting at $-u/2$,
try both signs of a change by $0.1$. Make the change only if exactly one
of the three potentials gives a central density that rounds to $1.00$.
This rule uses the density to choose the potential. The step and the
rounding precision were inferred after looking at Fig. 18.

| $u$ | $V_t$ | Selected $\mu$ | Central density | $B/\langle N\rangle$ | Published |
|---:|---:|---:|---:|---:|---:|
| $-4$ | 0.25 | 1.9 | 0.995743 | 0.331605 | $0.331592\pm0.000382$ |
| $-3$ | 0.25 | 1.4 | 1.003419 | 0.198847 | $0.198858\pm0.000382$ |

These are the only changes. The resulting 29 agreements are a consistency
check. The rule need not be the one used by the authors. At $u=-1$,
$V_t=0.25$, all three potentials give $P\le10^{-14}$, whereas the reading
is $0.0012254674\pm0.0003820402$. Even reaching its lower endpoint
$P=0.0008434272$ at $\mu=0.5$ would [cost at least](1005_5284_pairing_cost.csv)
$7.57\times10^{-5}t$ above the minimum in total energy. This bound allows
changes of particle number, spin and the entire pairing matrix. It gives
no information about the stopping test used in the original calculation.

The [comparison of Figs. 17 and 18](1005_5284_fig17_18.csv) separates
the choice of potential from the accuracy of the solver. The exchange
of axes in Fig. 17 fixes the line $\mu=-u/2$ pointwise. On this line
the intervals read from the two figures intersect at all ten uniform
points and at 28 of the 30 trapped points with $u<0$. The two
exceptions are precisely the two rows above. In Fig. 17 the intervals
are $[0.355062,0.355889]$ and $[0.207965,0.208927]$ respectively,
each containing the prediction at $\mu=-u/2$. Adjusting the potential
thus improves the count in Fig. 18 from 27 to 29 while reducing the
count in Fig. 17 from 29 to 27. At $u=-1$, $V_t=0.25$, both drawings
exclude zero. The interval from Fig. 17 is $[0.000864,0.002001]$.

To check one point install the `certify` extra and run

```sh
python benchmarks/kraus_hubbard/trap_bounds.py --verify-run a9896936b9
```

This uses the [two local fields](data_1005/fig18_fields.nc) and the
potential in the table. The columns `central_trial` and `central_error`
give the trial density and a bound on its error. The `tenths` column
records a signed change of potential in tenths of $t$ for the runs at
specified potential. The `inferred` column selects the density rule above.
Running [the script](trap_bounds.py) without arguments solves all 120
problems and writes both tables. Use `--shard i n` for independent parts
and an unsharded invocation in the same run directory for the tables.

### Sensitivity of the weakly paired point

Does the absence of pairing at three potentials settle the question
between them? For $u=-1$, $V_t=0.25$ the answer depends on the interval.
The [six additional tests](1005_5284_trap_sensitivity.csv) keep the
readings at the nominal abscissa $\mu=0.5$. The potentials were chosen
after locating the loss of stability of the normal solutions. They test
sensitivity to an error in the potential. All agreement counts retain
their original settings.

| $\mu$ | Mean number | Central density | Pairing per particle |
|---:|---:|---:|---:|
| $[0.4000,0.5088]$ | 20 | 1.08376 | 0 |
| $0.5090$ | 19.97365 | 1.08356 | $[0.001342319,0.001342321]$ |
| $0.5331$ | 16.02623 | 1.05690 | $[0.001698723,0.001698725]$ |
| $[0.5333,0.6000]$ | 16 | 1.05677 | 0 |

Here the densities and the two nonintegral mean numbers are rounded.
To justify the interval rows, start with the same normal field at
both endpoints of each interval. Its pair field vanishes exactly.
The verified contractions preserve this subspace. At their fixed points
the particle numbers are therefore even integers, the same at both
endpoints by the number bounds. Moreover, throughout the common ball
of radius $1.5\times10^{-7}$, the normal one-body matrix has no zero
eigenvalue at either endpoint. At a fixed density field the change
between endpoints adds a scalar matrix. Since the ranks coincide,
the occupied projectors coincide. Hence normal iteration from this
common centre gives the same minimizing determinant at both endpoints.

For every competing state its energy relative to this determinant is
affine in $\mu$ and nonnegative at the endpoints. It is nonnegative
throughout, and can vanish in the interior only if it vanishes at both
ends. Thus all minimizers throughout either interval are normal.
The other two rows have strictly positive lower bounds on pairing.
This argument leaves the locations of the transitions open.

In particular $\mu=0.5090$ accounts for both pairing readings and the
central density interval $[1.0625,1.09375]$ in Fig. 15. Moving the same
distance $0.0002$ into the intermediate region from the other end
gives $\mu=0.5331$. Its pairing is consistent with Fig. 17 but too
large for Fig. 18, and its density lies below the interval in Fig. 15.
Neither potential gives unit central density.

Run `trap_bounds.py --sensitivity` for the table or use the
[stored fields](data_1005/fig18_sensitivity.nc) for a single point.

```sh
python benchmarks/kraus_hubbard/trap_bounds.py --sensitivity --verify-run 0fba557699
```

## Repulsive pairing in Fig. 18

There are four nonzero readings at positive coupling whose drawing
intervals exclude zero. At $\mu=-u/2$ all three imaginary-time runs at
each of these four points give $P<5\times10^{-13}$. The
[additional tests](1005_5284_repulsive_bounds.csv) concern minimization at
fixed potential over all even quasifree states.

At $u=1$, $V_t=0.05$, a weighted trace inequality gives
$P\le10^{-14}$ at the minimum. The lower edge $0.0006804234$ of the
reading requires an excess total energy of at least $0.001704t$.
For this test we tried spin-symmetric normal fields at all 30 trapped
repulsive points. Nine such iterations converged, of which only this
one passed the inequality. The [archive](data_1005/fig18_normal.nc)
includes the 21 trials stopped at 500 steps. The test is sufficient
and a failed trial says nothing about the actual ground state.

Two other [bounds](../../docs/user_guide/hubbard_trap.ipynb#repulsion-and-spin-singlet-pairing)
use only positivity of the on-site repulsion. First, a minimizing state
with any nonzero pairing would require three consecutive particle
numbers with exactly degenerate ground energies among determinants.
Let $e_n$ be the lowest computed energy including the potential in sector
$n$, for $0\le n\le200$. Set

$$
 \Delta_3=\min_{0\le n\le198}\max_{n\le j\le n+2} e_j
             -\min_{0\le k\le200} e_k .
$$

At least one computed sector energy would have to decrease by $\Delta_3$
or more to permit such degeneracy. This is a diagnostic of the numerical
sector search. The $e_n$ are variational estimates, so $\Delta_3$ alone
cannot rule out pairing. To allow potential shifts $|d|\le0.1$, replace
$e_j$ by $e_j+dj$. For any triple the largest excess over the minimum is
at least $\max_{j,k}(e_j-e_k-0.1|j-k|)$, with $j$ in the triple and $k$
unrestricted. It is also at least half the absolute second difference of
the three energies. Take the larger of these two bounds and minimize over
triples to obtain the column headed “Lower bound with shifts”.

| $u$ | $V_t$ | $\Delta_3/t$ | Lower bound with shifts | Singlet cost in units of $t$ |
|---:|---:|---:|---:|---:|
| 1 | 0.05 | 0.239077 | 0.041763 | $1.85\times10^{-11}$ |
| 3 | 0.05 | 0.093207 | 0.004426 | $1.94\times10^{-7}$ |
| 4 | 0.10 | 0.003849 | 0.000761 | $3.95\times10^{-9}$ |
| 10 | 0.10 | 0.615037 | 0.415037 | $9.41\times10^{-7}$ |

Second, for singlet pairing the energy excess at fixed $\mu=-u/2$ is at
least $uN^2P^2/(4V(2V-1))$, with $V=100$. The last column uses the lower
edge of the pairing reading. To eliminate $N$, put one down spin on every
site with negative potential. Its total energy is
$-C=-\sum_x(u/2-V_t|x|^2)_+$. The hopping has norm at most four, so
$E\ge-(4+u/2-V_t/2)N$. For an energy excess below $0.01$ this gives
$N\ge(C-0.01)/(4+u/2-V_t/2)$. The table takes the smaller of $0.01$ and
the resulting bound. The file also gives the stronger inequality for
a spin-diagonal density matrix.

### Absence of pairing on a whole interval of potentials

For each of the four readings the following stronger statement holds.
On the open $10\times10$ square, **every** Gaussian minimum has $P=0$
throughout the indicated interval. The spin may vary in direction from
site to site. Energies include the potential. We do not prescribe any
particle numbers in the minimization.

| $u$ | $V_t$ | Potential interval | Lower edge of the reading | $r$ |
|---:|---:|---:|---:|---:|
| 1 | 0.05 | $[-0.6,-0.4]$ | 0.0006804234 | 3 |
| 3 | 0.05 | $[-1.6,-1.4]$ | 0.0055779827 | 4 |
| 4 | 0.10 | $[-2.1,-1.9]$ | 0.0008434125 | 3 |
| 10 | 0.10 | $[-5.1,-4.9]$ | 0.0023127978 | 6 |

The text before Fig. 18 specifies a central density of one without
tabulating the potentials. We centre these intervals on $-u/2$, the
line used in comparing the two drawings. We have no proof that the
authors' adjustments lie inside them. Equal **mean** spin populations
would give the same minimum, since a global spin rotation can make the
total spin expectation perpendicular to the quantization axis. A
prescribed particle number is a different constraint.

Use the [open-square argument](../../docs/user_guide/hubbard_trap.ipynb#repulsion-on-an-open-square)
with $h=T+\mathrm{diag}(\mu+V_t R_x^2)$, where $T$ has entries $-1$ on
nearest-neighbour edges. The sign of the hopping in Eq. (30) can be
changed by the sublattice sign. At the nominal potential, and at any
potential in steps of $0.1$, the integer test in the notebook suffices
for all three traps and $u=1,\ldots,10$. For the continuous intervals
we need only the beginning of that argument.

Suppose $F\ne0$. Let $\gamma$ be the normal density matrix, $K$ the
first variation of the normal energy and $S_j$ the sites at distance
$j$ from a corner. Put $A_j=\bigcup_{k<j} S_k$. For $1\le j<r$ and
$p=0,1$ let $H$ be the restriction of $h+upI$ to $A_j$ at $\mu=-u/2$.
The [integer calculation](open_square.py) verifies
$(40H)^2-16I>0$, so none of these restrictions has a zero mode in the
interval. It tests positive definiteness of an integer symmetric
matrix $M$ by positivity of all coefficients of $\det(xI+M)$, whose
roots are real.

The phase variation in the notebook supplies a spin direction $b$
in which every site orbital in a first triangle has the same occupation
$p\in\lbrace0,1\rbrace$. If that triangle is smaller than $A_r$, the induction
there extends it to $A_r$ using just the preceding invertibility tests.
This holds starting at **each** corner. The direction may initially
depend on the corner. Also $N>0$, since opposite spins on two distinct
central sites have energy $2\mu+V_t<0$.

For $p=1$, $K$ must be nonpositive on this spin in the triangle.
But $K\ge h\otimes I_2$. At the first three points even the corner
entry of $h$ is positive. At the fourth take amplitude $2$ on the
corner and $-1$ at each of its two neighbours. Its quadratic form
for $h$ is at least $0.1$. Thus only $p=0$ needs consideration.

If the spin is empty on $A_r$, it is also
empty on the hyperplane of $S_r$ perpendicular to the alternating
vector. Indeed $K$ commutes with $\gamma$, and its hopping from
$S_{r-1}$ onto this hyperplane has full range. On these empty
orbitals $K$ must be nonnegative and $K\le(h+uI)\otimes I_2$.

**The first two readings.** Take amplitude $2$ on $A_r\cup S_r$,
zero elsewhere. For $r=4$
change the two ends of $S_r$ to $1$. These vectors satisfy the
hyperplane condition. Even at the upper endpoint their quadratic
forms for $h+uI$ are $-19$ and $-2.25$, respectively.

**The fourth reading.** At $u=10$ the two triangles of radius $r=6$
based at the ends of the top row overlap. The empty directions there
must coincide. Otherwise both spins would be empty at a common site,
and adding one particle there lowers the energy since $h_{xx}<0$.
This gives a single empty direction on the top row. Apply $K$ to
each of these empty orbitals. The same-row terms are already in the
kernel of $\gamma$, and the only remaining term is the orbital
directly below. Induction empties this spin throughout the square.

Write the other spin density as $I-R$, $0\le R\le I$. Put
$d_x=-h_{xx}$ and let $k_x$ count the neighbours of $x$. By
$R^2\le R$ and Cauchy–Schwarz,

$$
 \mathrm{Tr}(hR)\le\sum_x(\sqrt{k_xR_{xx}}-d_x R_{xx})
 \le\sum_x\frac{k_x}{4d_x}<30.190.
$$

This bounds the lowering from $\mathrm{Tr}\thinspace h$ for a fully polarized
state. For a better trial take the two sublattices, one for each
spin, and act on their site orbitals by $I-\eta T$, $\eta=1/10$.
Use the orthogonal projectors onto the resulting spans. The two
Gram matrices are the restrictions of $I+\eta^2T^2$ since hopping
exchanges the sublattices. The sum of the two projectors is
$I-2\eta T(I+\eta^2 T^2)^{-1}$ and gives density one everywhere.
The double occupancy at each site is at most the occupation of the
spin initially absent. The sum of these latter occupations is
$\eta^2\mathrm{Tr}[T^2(I+\eta^2 T^2)^{-1}]$. Thus the lowering is
at least

$$
 (2\eta-u\eta^2)(\mathrm{Tr}\thinspace T^2-\eta^2\mathrm{Tr}\thinspace T^4)
 =0.1(360-29.44)=33.056.
$$

**The third reading.** Here $u=4$. The estimate $K\le(h+uI)\otimes I_2$
alone is too weak. We also use the equation for the perpendicular
spin $z$. Restrict attention to $A_3\cup S_3\cup S_4$ and let $X$ be
the real part of the $z,z$ block of $\gamma$ there. It is a positive
contraction. Write $Y=hX$ using the principal restriction of $h$.
Let $E=A_3$, $S=S_3$. For $x\in E$ the $z$ row of $K$ is just the
corresponding row of $h$ on spin $z$. Since $K\gamma\le0$, the block
$Y_{EE}$ is symmetric and for each $i\in S$,

$$
 \begin{pmatrix}Y_{EE}&Y_{Ei}\cr Y_{Ei}^{T}&Y_{ii}\end{pmatrix}\le0.
$$

Indeed the diagonal entry of $K\gamma$ on spin $z$ at $i$ is
$Y_{ii}+4\det\gamma_{ii}$. Dropping its nonnegative second term
preserves the inequality. Every edge used in these rows lies in the
restriction. Consequently $\mathrm{Tr}(J^T Y)\le0$ for any real matrix

$$
 J=\begin{pmatrix}A&2C\cr 0&D\end{pmatrix},
 \qquad (J+J^T)/2\ge0,
$$

on $E\cup S$ with $D$ positive diagonal. To see this, write $c_i$
for the columns of $C$. Apply the preceding inequalities to
$(c_i/D_{ii},1)$, weighting by $D_{ii}$. The remaining term pairs
$Y_{EE}$ with the positive Schur complement
$(A+A^T)/2-CD^{-1}C^T$. Extend $J$ by zero on $S_4$.

The row sums give $-6.1I\le K\le8.6I$. On this interval the chord
through the endpoints of the positive part bounds it from above.
Thus

$$
 K_+\le \tfrac{86}{147}(K+6.1I)
 \le \tfrac{86}{147}(h+10.1I)\otimes I_2 .
$$

On spin $b$ take any real $g$ on the fifteen sites. Choose real $f$
supported on $A_3\cup S_3$, with values on $S_3$ orthogonal to
$(1,-1,1,-1)$. Then $f$ is in the empty space, so $K_+ f=K f$. Expand the nonnegative quadratic form of
$K_+$ on $f+g$ and use the chord bound only on $g$. Subtracting the
nonpositive $\mathrm{Tr}(J^TY)$ yields

$$
 0\le a+\mathrm{Tr}(MX)\le a+\mathrm{Tr}\thinspace M_+ ,
$$

where

$$
 a=f^T h(f+2g)+\tfrac{86}{147}g^T(h+10.1 I)g,\qquad
 M=4\thinspace\mathrm{diag}(f_x(f_x+2g_x))-\tfrac12(J^T h+hJ).
$$

A small semidefinite optimization supplied $f,g,J$, recorded as
integers in thousandths in [the calculation](open_square.py).
Only the displayed inequalities are needed to verify them. For the
same coefficients at the two endpoints, $a+\mathrm{Tr}\thinspace M_+$ is
less than $-0.0193$ and $-0.0181$, respectively. To check the trace
bound, round the numerical positive part of the scaled integer matrix
and add $15I$. Exact arithmetic checks that the result dominates
both zero and the scaled matrix. Finally $a+\mathrm{Tr}\thinspace M_+$ is
convex in $\mu$ as a maximum of affine functions over $0\le X\le I$.
This gives the contradiction throughout the interval.

Run `python benchmarks/kraus_hubbard/open_square.py` with the `certify`
extra for the [four interval checks](1005_5284_open_square.csv).
The two margins in the file give the strict inequalities excluding
filled and empty spin directions in the respective tests. They are
not energy gaps of the variational problem. Run
`python benchmarks/kraus_hubbard/repulsive_bounds.py` to repeat the
normal trials and compare the archived number sectors.

## The free point in Figs. 9 and 18

At $u=0$ the text and caption of Fig. 9 give $C(0)=1/2$. The
published marker is at $0.506736\pm0.000319$. In Fig. 18 the homogeneous
point at the same coupling has $P=0.030287\pm0.000383$. There are
[free Gaussian ground states](1005_5284_free_shell.csv) with both
of these plotted values. This is a compatibility test. The two
coordinates enter the choice of state.

Let $V=100$. The one-spin hopping operator on the periodic square has
41 negative, 18 zero and 41 positive eigenvalues, counted with
multiplicity. Write $Q$ for the orthogonal projection onto its kernel,
$P_-$ for the projection onto its negative spectrum, and $r=18/V$.
By translation invariance $Q_{xx}=r$. Write $\gamma$ for the normal
density matrix and $F$ for the anomalous matrix. At half filling
Eq. (28) gives $P=\Vert F\Vert_F^2/V$, where the norm includes both spins.
Let $\overline C$ be the spatial mean of
$\langle(n_{x\uparrow}-n_{x\downarrow})^2\rangle$.

For any Gaussian ground state of this free Hamiltonian,

$$
 0\le P\le r/2,\qquad
 \overline C\le \tfrac12+r(r/2-P).
$$

Indeed, write $\gamma=I_2\otimes(P_-+Q/2)+X$. The negative levels are
filled and the positive levels empty. Hence $X$ and $F$ are supported
on the zero modes. Since the Nambu covariance lies between zero and one,
$\Vert F\Vert_F^2\le\mathrm{tr}(\gamma-\gamma^2)=rV/2-\Vert X\Vert_F^2$.
The on-site block of $I_2\otimes(P_-+Q/2)$ is $I_2/2$. Wick's formula
therefore gives

$$
 C_x(0)-\tfrac12=-2\det X_{xx}-2|F_{x\downarrow,x\uparrow}|^2
 \le \Vert X_{xx}\Vert_F^2 .
$$

Cauchy–Schwarz applied to $X=(I_2\otimes Q)X$ gives
$\sum_x\Vert X_{xx}\Vert_F^2\le r\Vert X\Vert_F^2$. This proves both inequalities.

One can attain the upper bound. Let $D$ multiply the two sublattices by
opposite signs. Let $R$ be reflection in the line between the two middle
columns. On the zero modes $D$ and $R$ are anticommuting involutions.
For $a^2+b^2=1/4$ take

$$
 X_{\downarrow\downarrow}=-X_{\uparrow\uparrow}
 =a(\cos\phi\thinspace D+\sin\phi\thinspace R)Q,\qquad
 F_{\downarrow\uparrow}=bDRQ .
$$

Use zero transverse spin coherence and no equal-spin pairing. The other
pair block follows by antisymmetry. As $DR$ anticommutes with $D$ and
$R$, the Nambu covariance squares to itself. Also $RQ$ and $DRQ$
have zero diagonal. Thus $P=2rb^2$ and at every site
$C_x(0)=1/2+2r^2a^2\cos^2\phi$. In particular $\phi=0$ gives the upper
bound. At the measured $P$ it is $0.510748$. Taking $\cos\phi=0.791623$
gives the measured moment. This example has a definite zero spin
imbalance and mean number 100, with number variance $6.057355$.
It breaks translation symmetry. A state of definite total number
would have $F=0$.

[The calculation](free_shell.py) verifies the energy, idempotence,
occupations and variances. It includes a localized Néel determinant
with one electron at each site. This state has $\overline C=1$ and
violates the bound. Its energy is zero, above the free ground energy
$-159.554175t$.

## Quartet states of the Hubbard model (arXiv:1305.4577)

This section repeats Table I and Fig. 2 of C. V. Kraus, M. Lewenstein and J. I. Cirac, _Phys. Rev. A_ **88**, 022335 (2013), [arXiv:1305.4577v2](https://arxiv.org/abs/1305.4577v2). The paper looks for the ground state of the Hubbard model on a periodic square lattice of 10×10 sites with equal numbers of up and down spins,

$$
H=-\sum_{\langle x,y\rangle,\sigma}\left(a^\dagger_{x\sigma}a_{y\sigma}+a^\dagger_{y\sigma}a_{x\sigma}\right)+U\sum_xn_{x\uparrow}n_{x\downarrow}+\mu\sum_{x,\sigma}n_{x\sigma},
$$

where the hopping is the unit of energy. It compares two classes of states. The Gaussian states are the ground states of Hamiltonians that are quadratic in the operators $a$ and $a^\dagger$ (`gHFT` in the paper). The quartet states (`FSBS` with $M'=4$ in the paper) divide the 200 modes into 50 groups of four,

$$
|\phi\rangle=V\prod_{n=1}^{50}\left(\cos\beta_n+\sin\beta_n\thinspace a^\dagger_{n1}a^\dagger_{n2}a^\dagger_{n3}a^\dagger_{n4}\right)|\Omega\rangle .
$$

Here $|\Omega\rangle$ is the state without fermions, the angles $\beta_n$ are free, and $V$ is any Bogoliubov transformation. Such a transformation replaces each operator $a$ by a linear combination of the operators $a$ and $a^\dagger$. The quartet states with $\beta_n=0$ are the Gaussian states.

- Table I gives the lowest energies of both classes for $(U,\mu)=(3,-0.5)$, $(5,-1)$ and $(6,-1.5)$ with $N=74$, 80 and 98 fermions, and a measure $\mathcal M$ of the pairing in the quartet states.
- Fig. 2 belongs to the quartet state for $(U,\mu)=(6,-1.5)$. With $m_x=n_{x\uparrow}-n_{x\downarrow}$ it shows (a) the spin correlations $C(y)=\langle m_{x+y}m_x\rangle$ on a path through the lattice, (b) their Fourier transform $S(k)=\sum_ye^{ik\cdot y}C(y)$ on a path through the Brillouin zone, and (c) the correlations $A(y)=\langle n_{x\uparrow}n_{x+y,\downarrow}\rangle$ on a line.

Figs. 1 and 3 are sketches.

~~~sh
python benchmarks/kraus_hubbard/reproduce_1305_4577.py --workers 71     # minimize and iterate, 150 core hours
python benchmarks/kraus_hubbard/reproduce_1305_4577.py --stage collect  # write the tables and draw, 5 to 20 minutes
python benchmarks/kraus_hubbard/reproduce_1305_4577.py --stage plot     # draw from the tables
~~~

[Our figure](repro_1305_fig2.pdf) has the layout of the published one.

| Table | Content |
| --- | --- |
| [`data_1305/table1.csv`](data_1305/table1.csv) | Published and lowest energies |
| [`data_1305/minima.csv`](data_1305/minima.csv) | All minimizations |
| [`data_1305/free_number.csv`](data_1305/free_number.csv) | Final numbers of particles and energies of the minimizations with any number of particles |
| [`data_1305/order.csv`](data_1305/order.csv) | Pairing and magnetic order of the lowest quartet states |
| [`data_1305/iterations.csv`](data_1305/iterations.csv) | Energy and pairing during 50,000 steps of the iteration of the paper |
| [`data_1305/stopped.csv`](data_1305/stopped.csv) | Number of steps and pairing when the iteration reaches the published energy |
| [`data_1305/fig2.csv`](data_1305/fig2.csv) | Fig. 2 |
| [`data_1305/agreement.csv`](data_1305/agreement.csv) | Differences from the published points of Fig. 2 |
| [`published_1305_4577_fig2.csv`](published_1305_4577_fig2.csv) | The published points, read by [`digitize_1305_4577.py`](digitize_1305_4577.py) |

### Method

**States with a fixed number of particles.** For Gaussian states with $N/2$ fermions of each spin we use Slater determinants with separate orbitals for the two spins. For quartet states we use products of $N/2$ pairs. Pair $n$ occupies two orbitals $v_n$, $w_n$ of each spin that no other pair uses, and its state is

$$
\left(\cos\beta_n\thinspace v^\dagger_{n\downarrow}v^\dagger_{n\uparrow}-\sin\beta_n\thinspace w^\dagger_{n\downarrow}w^\dagger_{n\uparrow}\right)|\Omega\rangle .
$$

A Bogoliubov transformation that exchanges $a$ and $a^\dagger$ for two modes of a group gives this form.

**States with any number of particles.** Other minimizations use all Gaussian states or all quartet states. In every final state the number of particles is an even integer and does not fluctuate; its variance is below $10^{-10}$. None of these minimizations ends below the best state with the published number of particles. States with 100 fermions, which have a lower energy at $U=6$, are not found in this way.

**Minimization.** Each minimization starts from random orbitals and random angles and uses L-BFGS until every component of the gradient is smaller than $10^{-7}$. With the published number of particles there are 1,024 minimizations of quartet states for $U=6$ and 256 for every other row of Table I. With any number of particles there are 72 minimizations of Gaussian states for each $U$ and 24 of quartet states for $U=3$ and 5.

**Iteration of the paper.** The paper alternates between a step of the orbitals along the negative gradient and a minimization over the angles. It starts "from an arbitrary initial configuration" and gives results for about 50,000 iterations. Our version takes one gradient step for the angles in place of the minimization. The step lengths are not published. We use two choices of the step lengths for the orbitals and the angles, (0.08, 0.025) and (0.16, 0.05). For each choice and each $U$ there are 48 random products of pairs as starts. For $U=3$ and 6 the iterations with the longer steps are repeated until they reach the published energy, for at most 400,000 steps.

**Pairing.** Eq. (85) of the paper defines

$$
\mathcal M=\frac2N\max\sum_{k,l}\left|\langle a^\dagger_{2k-1}a^\dagger_{2k}a_{2l}a_{2l-1}\rangle\right|,
$$

where the maximum is over all bases of the modes. States without pairing have $\mathcal M\le1$. For a product of pairs the maximum is $\mathcal M=1+\frac2N\sum_n|\sin2\beta_n|$. The function `gaussianx.observable.pairing.geminal_pairing` contains the proof.

### Settings that we inferred

**Zero of the energy.** Eq. (84) of the paper has the interaction $U\sum_x(n_{x\uparrow}-\frac12)(n_{x\downarrow}-\frac12)$, which adds $25U-UN/2$ to the energy. The published energies agree with the interaction $Un_{x\uparrow}n_{x\downarrow}$ used here. With Eq. (84) our energies would be lower by 36, 75 and 144. The published numbers of particles below 100 also belong to the interaction used here, because a negative $\mu$ in Eq. (84) favors more than 100 particles.

**Site and directions in Fig. 2.** The paper does not state the site $x$, the orientation of the paths or the direction in which the spins are measured. The energy gives no hint, because translations and reflections of the lattice and rotations of all spins do not change it. The published value $S(0)=\langle m_x\sum_ym_y\rangle=0.48$ shows that the spins are not measured along an axis on which the numbers of up and down spins are fixed, because $\sum_ym_y=0$ on such an axis. Our states have one such axis. For every state we choose the site, the orientation and the angle between this axis and that of the measurement for which the sum of the squared distances from the 41 published points is smallest, in units of the heights of the panels. For the states compared below the angle is between 69.7° and 70.6°.

**State in Fig. 2.** We draw a state of the iteration at the published energy $-209.3691$. Among the 48 random starts it is the one that needs the fewest steps, 65,480. It also has the smallest sum of squared distances.

### Comparison with Table I

| $U$ | $N$ | States | Published energy | Lowest energy | Minimizations | At the published energy | Below it |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 74 | Gaussian | $-152.4284$ | $-152.4284$ | 256 | 256 | 0 |
| 3 | 74 | Quartet | $-155.0148$ | $-155.1126$ | 256 | 0 | 222 |
| 5 | 80 | Gaussian | $-166.9931$ | $-166.9958$ | 256 | 28 | 70 |
| 5 | 80 | Quartet | $-172.1345$ | $-172.1345$ | 256 | 207 | 0 |
| 6 | 98 | Gaussian | $-206.804$ | $-208.0882$ | 256 | 0 | 5 |
| 6 | 98 | Quartet | $-209.3691$ | $-210.2384$ | 1,024 | 0 | 1,022 |

**Gaussian states at $U=3$ and 5, quartet states at $U=5$.** The published energies are minima. At $U=5$ some Gaussian states have energies that are lower by up to 0.003.

**Quartet states at $U=3$ and 6.** The published energies lie above most of our minima. They agree with the iteration of the paper before it has converged:

| $U$ | Published energy | Energies after 50,000 steps | Published $\mathcal M$ | $\mathcal M$ of the iteration at the published energy | $\mathcal M$ of the lowest state |
| --- | --- | --- | --- | --- | --- |
| 3 | $-155.0148$ | $-155.092$ to $-154.933$ | 1.2 | 1.194 to 1.197 | 1.199 |
| 5 | $-172.1345$ | $-172.134$ to $-171.199$ | 1.3 | 1.275 (minimum) | 1.275 |
| 6 | $-209.3691$ | $-209.137$ to $-208.414$ | 1.1 | 1.097 to 1.117 | 1.223 |

The ranges are over the 48 random starts with the longer steps. At $U=5$ the published energy is that of the minimum. Within 1,000 steps the energy comes close to that of a Slater determinant, and afterwards it decreases slowly, as the paper describes. At $U=3$, 42 of 48 iterations reach the published energy, and at $U=6$ all of them do, after 65,000 to 150,000 steps. At $U=6$ the pairing then has the published value. All minima at $U=6$ below the published energy have a stronger pairing, $\mathcal M\ge1.179$.

**Open question: Gaussian energy at $U=6$.** None of our minimizations with 98 fermions ends at the published energy $-206.804$. The nearest minima are $-206.936$ and $-206.632$. When the number of fermions can change, 25 of 72 minimizations end with 96 fermions at energies from $-206.877$ to $-206.779$. The published energy may belong to 96 fermions, or to an iteration that has not converged.

**Other numbers of particles.** At the published chemical potential for $U=6$, states with 100 fermions have lower energies, $-209.270$ (Gaussian) and $-210.723$ (quartet). The published states at $U=6$ and the published Gaussian state at $U=5$ are not the lowest ones for any other chemical potential either, because for every chemical potential a state with more fermions or a state with fewer fermions has a lower energy. The script [`population_bounds.py`](population_bounds.py) derives this from rigorous upper bounds of the energies and writes [`1305_4577_population_bounds.csv`](1305_4577_population_bounds.csv).

**Magnetic order at $U=5$.** The paper reports correlations at $U=5$ similar to those at $U=6$. For the lowest quartet state at each $U$ we average $S(k)$ over the site $x$ and measure the spins along the axis with fixed numbers of up and down spins. At $U=5$ the largest value is 10.33 at $k=(\pi,\frac45\pi)$, and $S(\pi,\pi)=0.84$. The antiferromagnetic order is thus modulated along one direction. At $U=6$ the largest value is 55.2 at $(\pi,\pi)$. At $U=3$ all values are below 0.9.

### Comparison with Fig. 2

The table gives the root mean square of the differences from the published points. The reading error is the uncertainty of a published point, which we read from the graphics of the paper. The last column belongs to the 20 quartet states with the lowest energies at $U=6$.

| Panel | Reading error | Drawn state (largest difference) | 48 states at the published energy | 20 lowest minima |
| --- | --- | --- | --- | --- |
| (a) | 0.0012 | 0.0071 (0.0246) | 0.0030 to 0.0306 | 0.0037 to 0.0104 |
| (b) | 0.0065 | 0.104 (0.220) | 0.029 to 0.165 | 0.126 to 0.157 |
| (c) | 0.0001 | 0.0016 (0.0028) | 0.0011 to 0.0066 | 0.0032 to 0.0053 |

**Open question: start of the published calculation.** None of these states agrees with all points within the reading errors. In each of the 48 states at the published energy two sites hold only 0.55 to 0.61 fermions, and every other site holds at least 0.79. The arrangement of the two sites depends on the random start, which the paper does not give. The two sites are neighbors in 19 states, and in the others their distance is between 2.2 and 5.4 lattice constants. In the 20 lowest minima they are always neighbors. The differences of these minima from the published points are similar to those of the 48 states, so the figure does not show whether the published state had converged.

**Averages over the site.** The paper mentions no average over $x$. The three panels cannot all be averages over the 100 sites, for any state. The script [`correlation_bounds.py`](correlation_bounds.py) contains the proof.

### Equation (77)

Eq. (77) of the paper gives the ground state of the Hamiltonian of Eq. (76) for $t=0$ as the product of the states $(a^\dagger_{n1}a^\dagger_{n2}\pm a^\dagger_{n3}a^\dagger_{n4})|\Omega\rangle/\sqrt2$. This Hamiltonian creates or removes all four fermions of a group. The states of Eq. (77) have two fermions in each group, so their mean energy is zero. The ground state is the product of the states $(|\Omega\rangle-\mathrm{sgn}(U)\thinspace a^\dagger_{n1}a^\dagger_{n2}a^\dagger_{n3}a^\dagger_{n4}|\Omega\rangle)/\sqrt2$ with the energy $-|U|$ for each group. It is the quartet state with $\beta_n=-\mathrm{sgn}(U)\thinspace\pi/4$ and without a Bogoliubov transformation.

### Differences from the benchmark page

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/fermi_hubbard/kraus_hubbard/) uses the tables `1305_4577_*.csv` and the files `1305_4577_*.nc` of [earlier scripts](https://github.com/LionSR/gaussianx/tree/1490cf00/benchmarks/kraus_hubbard). Its lowest quartet energies, $-155.1054$ at $U=3$ and $-209.9278$ at $U=6$, are higher than those above. Its picture has another layout and shows a converged state.

## Spin flips on a ring of four sites (arXiv:1206.3102)

This section repeats Fig. 2 and tests Theorem 1 of C. V. Kraus and T. J. Osborne, _Phys. Rev. A_ **86**, 062115 (2012), [arXiv:1206.3102v2](https://arxiv.org/abs/1206.3102v2). Fermions on a ring of $L=4$ sites flip their spins from down to up with the rate $\kappa$. Their density matrix obeys

$$
\partial_t\rho=-i[H,\rho]+\kappa\sum_x\left(j_x\rho j_x^\dagger-\frac12\lbrace j_x^\dagger j_x,\rho\rbrace\right),\qquad j_x=a^\dagger_{x\uparrow}a_{x\downarrow},
$$

$$
H=J\sum_{x,\sigma}\left(a^\dagger_{x\sigma}a_{x+1,\sigma}+a^\dagger_{x+1,\sigma}a_{x\sigma}\right)+u\sum_xn_{x\uparrow}n_{x\downarrow}+\mu\sum_{x,\sigma}n_{x\sigma}.
$$

The paper writes only the first of the two hopping terms. The hopping $J$ is the unit of energy, and $u=4$, $\mu=-2$ and $\kappa=1$. The evolution begins in the ground state $\rho_0$ with four fermions.

The paper approximates $\rho(t)$ by a Gaussian state $\rho_G(t)$. The rate of change of $\rho_G$ is the right-hand side of the equation above for $\rho_G$, projected on the tangent space of the Gaussian states. By Theorem 1 the result is the same for a whole family of metrics, and it equals the following rule: after every time step the Gaussian state with the same mean values of all products $c_kc_l$ takes the place of the state. Here $c_k$ are the Majorana operators $a^\dagger+a$ and $-i(a^\dagger-a)$ of all sites and spins.

- Fig. 2(a) shows the antiferromagnetic order of the ground state (squares) and the steady state, in which all spins point up (circles).
- Fig. 2(b) shows the distances $\mathrm d\Gamma=\Vert\Gamma_{\rho_G}-\Gamma_\rho\Vert_2$ of the covariance matrices $\Gamma_{kl}=\frac i2\langle[c_k,c_l]\rangle$ and $\mathrm d\rho=\Vert\rho_G-\rho\Vert_2$ of the states. Both are Frobenius norms.
- Fig. 2(c) shows the purities $\mathrm{tr}\thinspace\rho^2$ and $\mathrm{tr}\thinspace\rho_G^2$.
- Fig. 2(d) shows the numbers of up spins and of down spins.

Fig. 1 is a drawing of the projection.

~~~sh
python benchmarks/kraus_hubbard/reproduce_1206_3102.py --stage collect  # write the tables and draw, 20 seconds
python benchmarks/kraus_hubbard/reproduce_1206_3102.py --stage plot     # draw from the tables
~~~

[Our figure](repro_1206_fig2.pdf) has the layout of the published one.

| Table | Content |
| --- | --- |
| [`data_1206/correlations.csv`](data_1206/correlations.csv) | Fig. 2(a) |
| [`data_1206/evolution.csv`](data_1206/evolution.csv) | Fig. 2(b) to (d) |
| [`data_1206/time_steps.csv`](data_1206/time_steps.csv) | Root mean square of the differences from the published curves for several time steps |
| [`data_1206/agreement.csv`](data_1206/agreement.csv) | Differences from the published points |
| [`data_1206/metrics.csv`](data_1206/metrics.csv) | Test of Theorem 1 |
| [`published_1206_3102_fig2.csv`](published_1206_3102_fig2.csv) | The published points, read by [`digitize_1206_3102.py`](digitize_1206_3102.py) |

### Method

**Exact evolution.** The density matrix connects only states with equal numbers of down spins and equal numbers of up spins, which leaves 4,900 of its 65,536 entries. QuTiP builds the generator as a sparse matrix, and SciPy applies its exponential.

**Gaussian states.** The state stays the same under translations and under separate changes of the phases of the up spins and of the down spins. A Gaussian state with these symmetries is a mixture of the 256 states in which the occupation numbers of all momenta are fixed for both spins, and eight mean occupation numbers determine it. Each of the 256 states evolves exactly during one time step, which gives a table of the mean occupation numbers at the end of the step. The result of a step from any Gaussian state is the average of this table with the probabilities of the 256 states in that Gaussian state.

**Slow relaxation of the Gaussian states.** A down spin can flip only on a site without an up spin. The density $q$ of the down spins therefore obeys $\partial_tq=-\kappa(q-d)$, where $d$ is the density of doubly occupied sites. The density of the up spins is $1-q$, and a Gaussian state with the symmetries above has $d=q(1-q)$. In the limit of short time steps this gives

$$
q(t)=\frac1{2+\kappa t},\qquad C(t)=C_\infty+2q(t)\thinspace[C(0)-C_\infty]
$$

for the matrix $C$ of the mean values $\langle a^\dagger_{x\sigma}a_{y\sigma}\rangle$, where $C_\infty$ belongs to the steady state. In the exact evolution the hopping separates the fermions on doubly occupied sites, and at late times the number of down spins decays exponentially. At $t=20/\kappa$ the exact purity in Fig. 2(c) is 0.998, and that of the Gaussian state is 0.48.

**Theorem 1.** For a random Gaussian state of two sites the script projects $\partial_t\rho$ on the derivatives of the Gaussian states with respect to their 28 parameters. It uses the metrics $\Omega_\rho^\alpha(\sigma)=\frac12(\rho^{-\alpha}\sigma\rho^{\alpha-1}+\rho^{\alpha-1}\sigma\rho^{-\alpha})$ of the paper with $\alpha=0,\frac14,\frac12$. The mean values of all products $c_kc_l$ then change at the exact rates, up to $3\cdot10^{-15}$. At a state with an interaction in the exponent of the density matrix, the same projection has errors of 0.14, 0.07 and 0.04.

### Settings that we inferred from the figure

**Quantity in Fig. 2(a).** The paper does not define it. The mean values $\langle n_{1\uparrow}n_{x\downarrow}\rangle$ in the ground state agree with the squares up to 0.0002. For the steady state we draw $\langle n_{1\uparrow}n_{x\uparrow}\rangle=1$.

**Time axis.** The published curves have corners at 1, 2, ..., 417 on the time axis. The published exact curves agree with ours if the corner at 1 is the initial state, so that the axis is shifted by one unit. Our figure uses the time $t$ itself.

**Time step.** The paper does not state it. With 20 steps in the time $1/\kappa$ all curves agree after the first point. The differences in $\mathrm d\Gamma$ have a root mean square of 0.0005, compared with 0.0007 for 19 or 21 steps, 0.005 for 10 steps and 0.011 for 50 steps. In the limit of short time steps $\mathrm d\Gamma(2)$ is 1.27, while the published value is 1.15.

**First step.** The published curves follow if the first step starts from the ground state and the first Gaussian state takes its place at $t=1/20$. If the evolution begins with the Gaussian state that belongs to $\rho_0$, the root mean square for $\mathrm d\Gamma$ is at least 0.0029 for every time step in `time_steps.csv`.

### Comparison with the published figure

The corners of the published curves lie on a grid with a spacing of 1/12 point. All differences in this table are smaller than the spacing. The table leaves out the points at $t=0$.

| Curve | Points | Root mean square of the differences | Largest difference | Spacing of the grid |
| --- | --- | --- | --- | --- |
| 2(a), ground state | 4 | 0.0001 | 0.0002 | 0.0004 |
| 2(b), $\mathrm d\Gamma$ | 197 | 0.0005 | 0.0010 | 0.0012 |
| 2(b), $\mathrm d\rho$ | 198 | 0.0005 | 0.0010 | 0.0012 |
| 2(c), exact | 28 | 0.0001 | 0.0003 | 0.0004 |
| 2(c), Gaussian | 368 | 0.0002 | 0.0003 | 0.0004 |
| 2(d), exact, each spin | 19 | 0.0007 | 0.0012 | 0.0016 |
| 2(d), Gaussian, each spin | 127 | 0.0007 | 0.0013 | 0.0016 |

**The first point of the Gaussian curves.** At $t=0$ the published Gaussian curves show 1.662 fermions of each spin, 3.324 instead of 4 in total. Their purity of 0.0025 is below 1/256 = 0.0039, the smallest value for a normalized density matrix on 256 states. Both numbers agree with the matrix $0.831\thinspace I/256$, where $I$ is the identity matrix. The published $\mathrm d\Gamma(0)$ and $\mathrm d\rho(0)$ agree with this matrix and with the maximally mixed state $I/256$. The later points do not depend on this one. Our curves begin with the state $I/256$.

**Open question: origin of the factor 0.831.** The paper says only that "the initial state for the Gaussified evolution is a large distance from the ground state".

### Differences from the benchmark page

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/fermi_hubbard/kraus_hubbard/) uses the tables `1206_3102_*.csv` and the file `1206_3102_fig2_data.nc` of [an earlier script](https://github.com/LionSR/gaussianx/blob/8749d933/benchmarks/kraus_hubbard/reproduce_1206_3102.py). Its curves for 20 steps agree with ours up to $2\cdot10^{-11}$ for $t\ge1$. The picture on the page has another layout and also shows the limit of short time steps.

## Computing the states

Run long calculations as batch jobs. These entry points reuse completed
`gaussianx.experiment` runs. For the first command compute the independent
[projector grid](../hubbard_fgs/README.md) first or retain the archived
projector estimates. QuTiP is required for the open-system calculation.
Install the `certify` extra for the intervals in the trap and for
`population_bounds.py`, whose option `--verify` calculates the energies of
all stored orbitals again.

```sh
python benchmarks/kraus_hubbard/reproduce_1005_5284.py
python benchmarks/kraus_hubbard/reproduce_1305_4577.py
python benchmarks/kraus_hubbard/population_bounds.py --verify
python benchmarks/kraus_hubbard/correlation_bounds.py
python benchmarks/kraus_hubbard/reproduce_1206_3102.py --stage collect
```

For parallel runs use a common compilation cache and run directory.
The trap calculation accepts `--shard i n` for $0\le i<n$. After all
shards finish, run the same program without `--shard` to read the saved
runs and write the tables. It also accepts `--part`, with the
fixed-sector searches preceding their refinements and the initial
trajectories preceding their continuations.
The unsharded invocation in `trap_scan.py` gives the dependency order.

## A check independent of the variational calculation

In the homogeneous system let $x$ be the abscissa in Fig. 12 and $m$
the coefficient of $N$ in Eq. (30). For $u=6$ the increasing curve in
Fig. 12 gives $m=-x-3$. All [nine measured densities](1005_5284_density_axes.csv)
are consistent with the colours in Fig. 15 at these coordinates. For
$m=x-3$ only the five central points are consistent.

On a bipartite lattice the transformation
$c_{j\sigma}\mapsto(-1)^{j_x+j_y}c_{j\sigma}^{\dagger}$ sends $m$ to
$-u-m$ up to an additive constant in the Hamiltonian. For any state and
its image the densities at a fixed site sum to two. At $x=\pm1.5$ the
published sum exceeds two by $0.04007$, with a reading allowance of
$0.00089$. This excludes that particular relation between the two states.
The [bound above](#the-plateau-without-any-spin-hypothesis) excludes
both readings for Gaussian ground states even in the presence of
degeneracy. In Fig. 15 the
[paired intervals](1005_5284_density_partners.csv) can touch at just
one density. The last column also asks whether this density could be
the spatial mean in a fixed-number state with equal spin populations.
That additional restriction does not apply to a local density.

## Stationary densities and the ground state

The caption of Fig. 12 refers to a local density. On the periodic square a
translation can carry any site to the origin at no cost in energy. We
therefore test all 100 sites, the site $(4,4)$ used in the trap calculation
and, separately, the spatial mean. In the [comparison of stationary states](1005_5284_fig12_stationary.csv)
the excess is the total grand potential in Eq. (27) minus that of an
explicit trial state at the same potential, in units of $t$. This
difference gives a lower bound on the error in the minimum for a given
state. It does not require the trial state to be optimal.

At the four points $|x|=1.5,2$ there are 576 converged trajectories.
Keep the 394 for which the absolute imbalance, its variance and the
variance of the total particle number are each below $10^{-8}$.

| Density compared with the printed interval | Matches | Least excess in units of $t$ |
| --- | ---: | ---: |
| Site $(4,4)$ | 0 | — |
| Any one site | 86 | 1.21930 |
| Spatial mean | 48 | 1.38148 |

The last two rows may overlap. No one choice of initialization and seed
in this subset gives the four means. In the unrestricted calculation one
seed (general, 3) yields the four means, rounded to the resolution of
the figure. It was identified after inspecting all starts. Even after
optimizing the spin axis, the expectation of the squared population
difference is at least $0.720$ in each of these four states. This
coincidence does not identify the state in the paper. At $|x|=1.5$
the unrestricted bound excludes both readings for any Gaussian minimum.
At $|x|=2$ this question remains open.


## Symmetry of the pair state

An intensity plot loses the sign of a pair wave function. For example,
a sign change under a quarter turn is invisible in the squared modulus.
To check the $s$-wave statement in Fig. 20 use the down–up block $Z$ of
the Thouless matrix, stored as `Z_du_fig20` in the [trapped states](data_1005/stage3_trapped.nc).
Write $R_g$ for the permutation of sites under a symmetry $g$ of the
square about its centre. With the Frobenius norm put

$$
P_{A_1}Z=\frac18\sum_{g\in D_4} R_g Z R_g^T,\qquad
\eta=\frac{\Vert Z-P_{A_1}Z\Vert}{\Vert Z\Vert}.
$$

In [the seven states](1005_5284_fig20_symmetry.csv),
$\eta<3.1\times10^{-15}$ and $\Vert Z-Z^T\Vert/(2\Vert Z\Vert)<2.2\times10^{-15}$.
The symmetry already follows for the computed branch from the initial
singlet fields and the equivariance of the self-consistency map. The
calculation checks these symmetries after conversion to the pair matrix.
It does not imply continuous rotational symmetry or rule out other
stationary states.

Two [nearest-neighbour controls](1005_5284_fig20_controls.csv) separate the
test of the amplitude from a test of the intensity. Take the Fourier
symbols $\cos k_x-\cos k_y$ and $\sin k_x+i\sin k_y$, up to a nonzero
constant. A quarter turn multiplies these by $-1$ and by a phase
$\pm i$, respectively. Both intensities are invariant. Both amplitudes
give $\eta=1$, and their odd fractions are zero and one.

In the uniform system $Z(k,k')$ vanishes unless $k'=-k$. In a trap
there is no such selection rule. At fixed potential the fractions
$\sum_k |Z(k,-k)|^2/\Vert Z\Vert^2$ for the four panels in order are
$1.000,0.607,0.344,0.138$. The [shape comparison](1005_5284_fig20_comparison.csv)
uses a separate interval for the unknown height of each contour. For
each vertex it finds the range of the bilinear interpolant over its
coordinate box and then intersects these ranges over the contour.

The lower panels show $100(U-L)/I_{\max}$ for each contour, with $L$
the largest lower endpoint of these ranges, $U$ the smallest upper
endpoint and $I_{\max}$ the peak on the grid. A negative value rules
out a common height. There are 516 readings, including symmetry-related
points. Keep the vertex coordinates before rounding. Allow half of the
$0.5$ point stroke width and $0.13$ points for coordinate and frame
rounding, giving a half-width of $0.38$ PDF points in each direction.
Split this rectangle at mesh lines and evaluate the corners of each
piece. In the column headed *Grid line* keep only points on the mesh
lines crossing the rectangle. If there are two such lines, either
is allowed.

### Two orders of projection and inversion

For the uniform lattice a single vector momentum determines both
particles. In a trap one must specify how a function of two vector
momenta is reduced to one. The first row of the figure uses the marginal
$\sum_q |Z_{kq}|^2$. The second tests a different reduction. Let $H$
be the down-spin hole density matrix and $F$ the down–up anomalous
block of the Nambu covariance. For the pure state, $HZ=-F$ and $H$
is positive definite in the chart used here. On replacing each block
by its translation average before inversion one obtains

$$
D_{k,-k}=-\frac{F_{k,-k}}{H_{kk}},\qquad D_{kq}=0\quad(q\ne-k).
$$

This is also the unique minimizer of
$\mathrm{Tr}[(Z-D)^\dagger H(Z-D)]$ over matrices supported on $q=-k$.
Indeed, for each column the normal equation is
$[H(Z-D)]_ {k,-k}=0$, which gives the formula above. The
[residuals](1005_5284_fig20_projection.csv) in $HZ+F$ and in the
normal equations are below $2\times10^{-15}$. The projection changes
the observable. In particular $D_{k,-k}$ need not equal $Z_{k,-k}$.
The [two-mode defect](1005_5284_fig20_momenta.csv)
$H_{kk}(1-H_{kk})-|F_{k,-k}|^2$ vanishes for the uniform state to
roundoff and is positive throughout the sampled momentum grid in each
trap. The averaged blocks no longer describe a pure state.

Keep $\mu/t=3$ throughout. For the last row use the curvature inferred
from Fig. 19. The two additional [ground states](1005_5284_trap_pairing.csv)
at $V_t/t=0.025,0.125$ converged in 240 and 167 updates respectively,
with residuals below $10^{-9}$. This use of the projected amplitude
was suggested by the comparison itself. The paper does not specify it.

| Intensity | Curvature | Coordinate box, of 31 | Grid line, of 31 | Linear colour scale, of 4 panels |
| --- | --- | ---: | ---: | ---: |
| $\sum_q \lvert Z_{kq}\rvert^2$ | Printed | 23 | 21 | 1 |
| $\lvert Z_{k,-k}\rvert^2$ | Printed | 24 | 20 | 1 |
| $\sum_q \lvert F_{kq}\rvert^2$ | Printed | 18 | 12 | 0 |
| $\lvert D_{k,-k}\rvert^2$ | Printed | 30 | 25 | 3 |
| $\lvert D_{k,-k}\rvert^2$ | Half | 31 | 28 | 4 |

There is a further check because the [source](published_1005_5284_fig20.csv)
retains the colours of the filled regions even though it lacks height
labels. The red component gives a colour index $c$ in steps of $1/63$.
For the [linear scale test](1005_5284_fig20_scales.csv), ask whether
there exist an offset $a$ and step $d>0$ for the whole panel such that
each allowed height interval $[L_j,U_j]$ intersects
$[a+c_jd,a+(c_j+1)d]$, with no upper cutoff for $c_j=63$. Equivalently,
when the individual intervals are nonempty, impose

$$
L_i-U_j\le(c_i+1-c_j)d
$$

for every $i$ with $c_i<63$ and every $j$. These inequalities eliminate
$a$. The last column uses the full coordinate boxes. Requiring
consecutive heights $a+jd$ is stronger for these panels. Only the
uniform panel admits that prescription for the weighted projection.
For example at the label $V_t/t=0.1$ with half curvature one would need
$d\ge0.09947$ and $d\le0.09261$. Even with free heights, imposing
the grid lines excludes contour 1 at $0.1$ and contours 3 and 6 at
$0.25$. Thus the shape comparison leaves the precise reduction of the
trapped pair function open.
