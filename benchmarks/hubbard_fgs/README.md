# Gaussian states of Hubbard fermions on rings and squares

[Shi, He, Liu and Zhang](https://arxiv.org/abs/2308.06700v1) test the Gaussian
variational method over a range of particle densities on finite lattices.
Two features make this an informative test of gaussianx. At equal mean spin
populations one can bound the minimum over all Gaussian states. For unequal
populations the same Hamiltonian has several stationary states whose
energies differ appreciably.

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/fermi_hubbard/shi_2023_hubbard_fgs/)
gives the comparison figure by figure. Hopping is one, boundary conditions
are periodic, $V$ is the number of sites and $\rho_\sigma$ is the population
of spin $\sigma$ divided by $V$. Reported energies exclude the chemical
potential. The [balanced table](2308_06700_balanced.csv) gives **total**
energies. The ring and square comparison tables give energies **per site**.
The two-body binding energy is $-E-4D$ for two particles in $D$ spatial
dimensions.

## Repeating the comparisons

Install `gaussianx[benchmarks,digitize,certify]` and run the commands below
in this directory. The first command requires the [v1 PDF](https://arxiv.org/pdf/2308.06700v1).
The saved readings can also be used directly.

```sh
python digitize_2308_06700.py 2308.06700v1.pdf
python gaussian_bounds.py
python uniform_spin.py
python reference_checks.py
python projector_analysis.py
python reproduce_2308_06700.py
python ring_spirals.py
```

`--plot-only` on `reproduce_2308_06700.py` draws the six figures and the separate
comparison of stationary states from the saved
tables and arrays. `--summarize` updates the Gaussian comparisons without
drawing the figures. `--compute` requests the Gaussian calculations
in [balanced.py](balanced.py), [spin_scan.py](spin_scan.py) and
[spin_waves.py](spin_waves.py). These use the experiment store under
`--root` and admit separate shards. Run the unsharded command on the same
store for the reductions and any required continuations. The large searches
belong in batch jobs. [controls.py](controls.py) gives four independent
real-space checks. Its `--exact` option uses the QuSpin adapter on the
$4\times4$ square, with `gaussianx[quspin]` installed. Use `--curve`
for the twelve nonzero couplings at each filling. The same store
allows either command to reuse the results at $U=-4$.

### Published ordinates and errors

[The 1,091 readings](published_2308_06700.csv) are calibrated against the
labelled ticks on pages 4–6. Of these, 156 are matrix product state (MPS)
references, comprising 78 energies in Figs. 2 and 6 and 78 double
occupancies in Fig. 3. No MPS calculation is required. The experimental
points appear only in the authors’ panels. The comparison concerns the theoretical curves.

As an independent check on the readings, [reconstruct the ratios](2308_06700_published_ratios.csv)
using only the three published curves. For a Gaussian energy $a$ and
reference energy $b$ with coordinate bounds $d_a,d_b$, compare
$|1-a/b|$ with the separately drawn ratio $r$. A bound on the combined
reading error is

$$
d_r+\frac{d_a+|a/b|d_b}{|b|-d_b}.
$$

It follows from the reverse triangle inequality when $|b|>d_b$.
The intervals are disjoint in 7 of 26 tests in Fig. 2 and 5 of 52 in
Fig. 6. All 26 in Fig. 4 overlap. A further 52 errors on rings and 78 on
squares lack the two corresponding energy curves in the paper. These
are marked `unavailable`. The bounds concern the coordinates of the
drawings. They do not account for statistical or variational errors.

If a curve reports $|1-e/q|$, first compute the Gaussian energy $e$ and
read the reference $q$ independently. A reading error $r<|q|$ in the
denominator contributes at most $|e/q|r/(|q|-r)$ to the error in the
ratio. Add the separate allowance for reading the plotted ratio.
[The pointwise comparison](2308_06700_comparison.csv) distinguishes
calculations using a published denominator from those using a different
reference. Fig. 2 gives the MPS denominator only for $L=60$, and Fig. 4
gives the Monte Carlo denominator only for $L=10$. The other sizes supply
published ratios alone. No denominator is inferred from a ratio.

### One ring shown twice

The half-filled $L=60$ ring is common to Figs. 2(b,d) and 6(a,b).
The two Gaussian energy readings have disjoint intervals at five
couplings, and the two MPS readings at six. Nevertheless **all thirteen
pairs of relative errors agree** to the accuracy of the drawing.

To test a possible explanation, intersect the intervals for the two
plotted errors at each $U$. For each combination of energy curves, bound
$a/b$ by its extrema at the four corners of the reading rectangle.
Map this range under $x\mapsto |1-x|$, including zero whenever it
contains one. The table counts intersections with the common error
interval. The [full comparison](2308_06700_shared_ring.csv) includes
all combinations and uses the Gaussian calculation as an additional
numerator.

| Gaussian energy | MPS in Fig. 2(b) | MPS in Fig. 6(a) |
|---|---:|---:|
| Fig. 2(b) | 7 | 13 |
| Fig. 6(a) | 6 | 8 |
| Computed minimum | 7 | 13 |

In particular the Gaussian energy in Fig. 2(b) and the reference in
Fig. 6(a) suffice to account for both error curves at once. The open
squares in the reproduction of Fig. 2(d) use this second denominator
with the computed energy. This is a consistency check made after
comparing the panels. The actual choice of reference is unknown.
The quarter-filled ring has different spin populations in the two
figures. At $U=-10$ the Fig. 2(a) energies give $0.904$%, while the
Fig. 2(c) curve gives $1.088$%. No alternative MPS denominator is
available there.

### The balanced problem

The [number and gap equations](../../src/gaussianx/models/hubbard_equilibrium.py)
and an independent angular imaginary-time descent agree within
$2.16\times10^{-10}$ in energy per site at all 595 interacting parameter
points. The 21 free limits are evaluated from the kinetic spectrum.
The [real-space checks](2308_06700_real_space.csv) use the full covariance
matrix. Their binding energies agree with the pair calculation to
$10^{-10}$. At zero interaction the degenerate kinetic shell need not
have a unique occupation.

Run `python balanced.py --verify` for a
[consistency check of all 616 solutions](2308_06700_solution_checks.csv).
Solve the two scalar equations with the current bracketed root finder
and subtract the archived values. The maximum difference in total
energy is below $4.6\times10^{-13}t$. For $U<0$, write
$R=(|U|/2V)\sum_k[(\epsilon_k-\nu)^2+\Delta^2]^{-1/2}-1$.
At positive gap the code checks $|R|$. At zero gap it checks
$\max(R,0)$ and the count below the effective chemical potential $\nu$.
The maximum residual, including the number error per spin and site, is
below $6.2\times10^{-16}$. The final column tests the wrong sign for
the coefficient of $N$. This repetition uses the same stationary
equations. It is separate from the imaginary-time comparison.

In Fig. 5(c) $d=\rho^2$ at $U=0$ for a Slater determinant. The
[limit from negative coupling](../../docs/user_guide/hubbard_minimum.ipynb#the-free-determinant-and-the-limit-of-weak-attraction)
may differ on a finite lattice. For instance, as $U\to0^-$ the
$10\times10$ square with ten particles per spin has nine full levels
and one particle per spin shared among four more levels. Its anomalous
density tends to $\sqrt{3}/100$, giving $d=0.0103$.

Neither agreement between algorithms nor stationarity establishes global
minimality. A [quadratic lower bound](../../docs/user_guide/hubbard_minimum.ipynb)
holds for every even Gaussian state with the prescribed mean number,
including spin mixing and broken translation invariance. A product of pairs
with dyadic occupations of the correct sum gives a complementary upper
bound. [Interval arithmetic](gaussian_bounds.py) with 192 bits encloses
the total minimum energy to $2\times10^{-14}$ and the double occupancy of
a minimizer to $10^{-10}$. The chemical potential and gap determine a
choice of weights. The validity of the bounds does not require either
input to solve the equations to a specified tolerance.

The [enclosures](2308_06700_gaussian_bounds.csv) and
[comparisons](2308_06700_bound_comparison.csv) cover 410 directly
comparable readings at nonzero interaction and equal spin populations.
For comparison of per-site energies, the column `scale` multiplies the
reading and its uncertainty by $V$. The blue $L=40$ path in Fig. 1(a)
exceeds the maximum binding at seven couplings. At $U=-4$, the blue
vertex in the original `Fig1.eps` is at ordinate 257.918, with ticks 313
and 43.5 corresponding to binding energies 0 and 8. This gives
$1.635087$, compatible with the PDF reading $1.635115\pm0.000224$.
The Gaussian upper limit is $1.63140543566066$. The restriction to
Gaussian states is essential. The exact two-particle problem and the
thermodynamic limit of Eq. (23) are separate comparisons.

### Testing the energy and double occupancy of the same state

A double occupancy outside the interval for a minimizer might come from an
unfinished minimization. Is it compatible with the **reported energy**
even in that case?

Let $D$ denote the double occupancy per site and $E_g$ the total energy
at $U=-g$. At fixed mean number, let $B_h$ be a lower bound on the
Gaussian minimum at $U=-h$. For any one Gaussian state,

$$
 E_g=E_h+(h-g)VD\ \ge\ B_h+(h-g)VD.
$$

For an interval $D_-\le D\le D_+$ use $D_+$ when $h\lt g$ and $D_-$ when
$h>g$. Take the best bound over available $h$ at the same lattice size
and filling. The [two additional couplings](2308_06700_auxiliary_bounds.csv),
$h=11.6$ at $\rho=0.25$ and $h=1.5$ at $\rho=0.10$, were chosen after
inspecting Fig. 5. The inequality holds for every $h$. The potential
and gap in those rows are rounded solutions of the number and gap
equations and need not be exact.

There are [268 occupancy readings](2308_06700_occupancy_cost.csv) at
nonzero interaction in this comparison. In Fig. 6(d) use
$D_{\rm att}=1/2-D_{\rm rep}$ at half filling. Pairing with all
corresponding Gaussian energies gives [107 tests](2308_06700_joint_bounds.csv),
including repeated panels. Two fail. Both concern the same $10\times10$
square with $\rho=1/4$ at $U=-12$. The upper endpoint of the energy in
Fig. 4(a) is $-324.519040t$ after multiplication by 100. Taking
$h=11.6$ gives $B_h=-315.33823620075329t$, so

$$
 D\ge\frac{-315.33823620075329+324.519040}{40}
       >0.22952009.
$$

The upper endpoints of the two readings in Fig. 5(a,c) are
$0.22908403,0.22908761$. They require energies at least $0.0174425t$
and $0.0172993t$ above the Fig. 4(a) interval. Thus at the stated mean
number no Gaussian state, stationary or otherwise, accounts for both
the energy and either occupancy. At $\rho=0.10$, $U=-2$, the third
discrepant occupancy requires at least $0.02534t$ above the Gaussian
minimum. There is no corresponding energy in Fig. 4.

An independent check uses the centre lines in the [original EPS files](https://arxiv.org/src/2308.06700v1).
Here $y$ is the ordinate in the drawing commands before transformation.
The tick pairs give the affine conversion. Each result agrees with
the reading from the PDF within the coordinate allowance. The test
concerns the encoded paths, which can resolve differences narrower
than a printed stroke.

| Panel | $\rho$ | $U/t$ | $y$ | Two ticks $(y,\mathrm{value})$ | Value |
|---|---:|---:|---:|---|---:|
| 4(a) | 0.25 | −12 | 275.347 | (254.5, −3), (84.5, −1) | −3.24525882 |
| 5(a) | 0.25 | −12 | 26.582 | (147.4, 0.1), (53.8, 0.2) | 0.22907906 |
| 5(c) | 0.25 | −12 | 208.382 | (463.369, 0), (18.131, 0.4) | 0.22907928 |
| 5(c) | 0.10 | −2 | 451.383 | (463.369, 0), (18.131, 0.4) | 0.01076817 |

### Error allowed in the particle number

Write $\delta=\langle N\rangle-2m$. In the [quadratic bound](../../docs/user_guide/hubbard_minimum.ipynb#bounds-from-a-trial-chemical-potential-and-gap)
keep the same weights and $\nu=hm/V-\mu$. Replacing $m$ by
$m+\delta/2$ in the constant term gives

$$
 E_h\ge B_h-\mu\delta-\frac{h}{4V}\delta^2.
$$

A discrepancy $b>0$ in total energy therefore requires
$|\mu|r+hr^2/(4V)\ge b$ for $r=|\delta|$. At the point shared by
Figs. 4 and 5 this requires a change in mean number of at least
$0.00282$ particles. For the [binding energies](2308_06700_binding_number.csv)
the two possible extensions away from exactly two particles differ.
Keeping the subtraction $4D_{\rm space}t$ fixed uses $\mu$ as above.
Shifting the band bottom by $2D_{\rm space}t$ per particle replaces it
by $\mu-2D_{\rm space}t$, where $D_{\rm space}$ is the spatial dimension.
At $U=-4$, $L=40$ in Fig. 1(a) the respective lower bounds on the
absolute number error are $0.0012438$ and $0.0043422$. These are
necessary changes if a number error is to explain the discrepancy.
The authors' actual number residuals are unknown.

### Spin imbalance

A particle–hole transformation on the down spins maps complementary
fillings to two equal populations in the repulsive frame. At $U=-g$,
the energy shift is $-gN_\uparrow$ and
$d_{\rm att}=\rho_\uparrow-d_{\rm rep}$.
[All 2,819 optimization records](2308_06700_spin_starts.csv) include
repeated tolerances and continuations. The
[summary by trial family](2308_06700_spin_families.csv) counts 2,504
starts at 96 interacting points. Each family counts its own starts.
For example, at half filling the first spin-mixed and collinear
minimizations start from the same Néel determinant at $g=2,\ldots,12$
on both lattices. The two searches then permit different variations.
A continuation keeps the original label. A failed earlier attempt
is retained even if the continuation converges. A small gradient is a
stationarity test and does not order competing local minima.

[The 84 waves](2308_06700_waves.csv) start from site- or bond-centred
collinear order at $2k_F$. A spin rotation before the inverse transformation
turns the modulation into a pair field at
$Q=2\pi(L/2-N_\uparrow)/L$. The largest change in energy is
$3.42\times10^{-13}$ in total. The [other branches](2308_06700_branches.csv)
include normal determinants and an excited shell on the square.
[The ratios](2308_06700_ratios.csv) use the same published MPS denominator
for every branch. The piecewise choices in [compare_branches.py](compare_branches.py)
were made after seeing the energy curves. The original spin-mixed and
collinear predictions remain in the tables. At $U=0$ both searches use
the same free determinant. The pointwise comparison counts it once for
each observable and reference.

Two tests are independent of any reconstruction of the initialization.
First, a fixed variational family gives a concave energy as a function
of $U$, with slopes bounded by the minority density. The reported
$\rho_\uparrow=0.13$ curve violates the upper bound between $-12$ and $-11$.
Second, on the square at $\rho_\uparrow=0.25$, five plotted energies lie
above the normal determinant. At $U=-1,-2,-3,-4$, a promotion of four
orbitals of each spin into the next kinetic shell gives the displayed
energy within its reading uncertainty. A rotation of one promoted orbital
towards its hole lowers this energy. This state is stationary and unstable.

### Spin spirals on the half-filled ring

At half filling on 60 sites, eight energies in Fig. 6(a) are too
high for the Gaussian minimum. Could a slowly rotating Néel vector
account for them? A single extra turn gives an energy in the drawing
interval at $g=4,8,9,11$. **At all four couplings it misses the
corresponding ratio** in Fig. 6(b) with the MPS denominator of
Fig. 6(a). The zero-turn solution gives all four ratios. We can
exclude other windings within the following class.

In the repulsive frame consider a Slater determinant of rank $L=60$
with unit charge at each site. Let $S_i$ be $g/2$ times the local
spin vector in Pauli units, contracted with the Pauli matrices.
Suppose that, up to a global rotation,

$$
 S_i=z\sigma_z+R(\cos(qi)\sigma_x+\sin(qi)\sigma_y),
 \qquad q=\pi-2\pi m/L,\quad 0\le m\le30.
$$

Reflection accounts for the opposite winding. Write
$x^2=z^2+R^2$, so $x\le g/2$. Let $P$ be the occupied projector,
$T$ the hopping matrix, and $F=T-S$. We require stationarity in
the form $[F,P]=0$. This includes excited determinants. We make
no assertion here about more general spin textures or an additional
spin-dependent potential in the stationarity equation.

The attractive energy per site in hopping units is
$e=\mathrm{Tr}(FP)/L+x^2/g-g/4$. Put

$$
 \Phi(s)=s/g-g/4-L^{-1}\sum_k\sqrt{\epsilon_k^2+s},
 \qquad \epsilon_k=-2\cos k .
$$

Since $\mathrm{Tr}\thinspace F=0$, the first term in $e$ is at least
$-\mathrm{Tr}\lvert F\rvert/(2L)$. In fact,

$$
 e\ \ge\ \Phi(x^2)+
 \frac{z^2+R^2\sin^2(\pi m/L)}{(2+x)^3}.
$$

To see this, compare $D=T^2+x^2 I$ with $F^2=D-(TS+ST)$. On
$[0,(2+x)^2]$ the second derivative of $\sqrt u$ is at most
$-1/[4(2+x)^3]$ in the interior. Apply the scalar tangent inequality
with this quadratic remainder to each pair of eigenvalues of $D,F^2$.
Weight by the squared overlap of the two eigenvectors and sum.
The linear term vanishes by the spin trace. The quadratic term uses
$\mathrm{Tr}(TS+ST)^2=16L(z^2+R^2\sin^2(\pi m/L))$, since each
edge contributes the square of the sum of its endpoint fields.
At $x=0$ the two matrices coincide.

The [interval checks](ring_spirals.py) cover $g=4,\ldots,12$.
For each such coupling $\Phi$ decreases up to $16/9$, where it is
more than $0.005$ above the upper end of the reading interval.
The latter exceeds $\min\Phi$ by less than $0.0015$. Hence a match
requires $4/3\lt x\le6$. On this interval $x^2/(2+x)^3\ge0.048$.
For $m\ge4$ the excess is therefore at least
$0.048\sin^2(\pi/15)>0.00207$. This leaves $m=0,1,2,3$.

The same estimate gives $z^2<0.0015\cdot8^3$ and thus $R>1$.
In momentum space let $b_k,d_k$ be the half-sum and half-difference
of $\epsilon_k,\epsilon_{k-q}$. The eigenvalues of $F$ are
$b_k\pm w_k$ with $w_k=\sqrt{(d_k-z)^2+R^2}$. Since
$\lvert b_k\rvert\le2\sin(3\pi/60)<0.313$, the gap between the
bands exceeds $1.37$. A commuting projector other than the filled
lower band would increase $\mathrm{Tr}(FP)/L$ above its minimum
by more than $1.37/60$, already too much.

For the filled band, differentiating the sum of its eigenvalues
plus $Lx^2/g$ gives the two self-consistency equations

$$
 L^{-1}\sum_k 1/w_k=2/g,\qquad \sum_k d_k/w_k=0.
$$

Pairing $d_k$ and $-d_k$ in the second identity forces $z=0$.
The first then has a unique positive solution. Its energy is the
minimum of the convex function obtained from $\Phi(s)$ by replacing
$\epsilon_k$ by $d_k$. Bound it from above by the value at the
computed $s=R^2$ and from below by the tangent there on $[0,g^2/4]$.
Each [energy interval](2308_06700_ring_spirals.csv) has width
$2\times10^{-11}$. The $m=0$ values enclose the earlier independent
bounds for the Gaussian minimum. The $m=2,3$ values are too high
throughout. Direct substitution of all 36 states in the real-space
imaginary-time equation gives a maximum residual below $10^{-13}$.

Thus among the eight discrepancies only the four listed above
admit such a stationary spiral at the reported energy. None of the
eight can be reconciled with both panels in this class. For example
at $U/t=-4$ a single turn gives $-2.467903t$ per site, compared
with $-2.467882t$ in Fig. 6(a). The error ratio misses Fig. 6(b)
by at least $0.00038$ even after both reading allowances.

### Uniform spin in the repulsive frame

A comparison at the same **mean** populations can be made without
solving an evolution equation. Put $V=100$, $n=V\rho_\uparrow$ and
$g=-U\ge0$. Let $B(m)$ be the sum of the $m$ lowest levels of the
one-spin hopping matrix, with linear interpolation for nonintegral $m$.
Require only that the vector of the three local Pauli expectations be
the same at every site of the repulsive model. The least attractive
energy per site under this condition is

$$
 e_{\rm unif}(n,g)=
 \min_{j=0,\ldots,n}
 \left\lbrace\frac{B(n+j)+B(n-j)}{V}
    -g\frac{n(V-n)+j^2}{V^2}\right\rbrace.
$$

Indeed, the two repulsive populations have sum $2n$. Resolve the spin
along the common vector and write $2j/V$ for its length. The two
populations in this basis are $n\pm j$. The variational principle
applied to each diagonal spin block gives the kinetic bound in the
formula. If $s_i$ is the total density at site $i$, Wick's rule gives
double occupancy at least $s_i^2/4-j^2/V^2$. The omitted anomalous
term is nonnegative. Average over the sites and use
$\sum_i s_i^2/V\ge(2n/V)^2$. Subtract $gn/V$ to return to the
attractive energy. The resulting bound is concave between consecutive
integers in $j$, so a minimum occurs at an integer. All four fillings
satisfy $n\le V/2$.

For equality, fill the two sets of plane waves. Rotate the spin vector
into the transverse plane so that both repulsive populations have
mean $n$ in the measurement basis. Undo the particle–hole transformation.
The difference of the attractive populations is sharp. Their sum need
only have the stated mean. Omitting the rotation for $j>0$ fails the
population test.

The [calculation](uniform_spin.py) evaluates the kinetic sums using
$2\epsilon_k\in\mathbb Z+\sqrt5\thinspace\mathbb Z$ and integer bounds on
$\sqrt5$. For all [52 points](2308_06700_uniform_spin.csv) it then
constructs the states in real space. The shift of energy and the
imaginary-time derivative agree with the formulas to $10^{-13}$.
Eleven reported energy intervals lie above the uniform minimum, so
those points cannot be global Gaussian minima at the specified mean
populations. Twenty lie below it, requiring nonuniform spin in the
repulsive frame if they are to come from Gaussian states. For the other
21 the intervals overlap.

In particular, at $n=13$ and $g=10,11$ the two shells contain 21 and
5 particles, so $j=8$. Their total kinetic energy is $-38-18\sqrt5$.
The resulting energies per site are $-1.97749224$ and $-2.09699224$.
Even the lower ends of the published intervals exceed these energies
by $0.001996t$ and $0.002904t$, respectively. These are precisely the
two points where the inferred branches leave the square energies
unexplained. At $n=5$, $g=10$ the uniform state with $j=4$ also improves
on the lowest energy found from the recorded spin-mixed starts by
$0.0001423t$ per site. The values from those starts are retained.

### Stationary determinants with constant charge and spin

Can the two remaining readings at $n=13$ come from a stationary
determinant, possibly excited, with uniform charge and spin in the
repulsive model? For $g=10$ the answer is no. For $g=11$ there is such
a determinant, and it must be fully polarized. This statement concerns
stationarity under all orbital rotations preserving the mean populations.
The orbitals themselves need not have translation symmetry.

Write $2j/V$ for the spin length as above. The case $j=0$ is excluded
at both couplings by the energy of the two filled seas with 13 particles
each. Choose the spin quantization axis along the nonzero polarization,
which is transverse to the measurement axis. In this basis the occupied
projector commutes with

$$
 F=T-(gj/V)\sigma_z .
$$

Indeed this is the first variation of the repulsive energy, up to a
scalar. A multiplier for the imbalance in the measurement basis vanishes
because a global spin rotation can vary this imbalance to first order
without changing the energy.

The Slater determinant is therefore an eigenvector of the sum of $F$
over the 26 particles. Expand it in plane-wave determinants $I$ in the
chosen spin basis. Every term with nonzero coefficient has the same
eigenvalue. If its two populations are $13+k,13-k$ and its total
kinetic energy is $K_I$, the common eigenvalue is $K_I-2gjk/V$.
Consequently the **total** attractive energy $E$ satisfies, for each
such $I$,

$$
 E=K_I-\frac{g}{V}\lbrace13(100-13)+k^2\rbrace+\frac{g}{V}(j-k)^2.
$$

This identity also applies to a partially occupied degenerate level
of $F$. It avoids assuming that $j$ is an integer.

For fixed $k$, the first two terms are least when the lowest levels
of each spin are filled. Denote this total by $B_k$. The
[enumeration](2308_06700_uniform_excitations.csv) discards $B_k$
above the reading interval and gives the following possibilities.
All energies in the table are totals in units of $t$. The last
column is a lower bound for any excitation above the first positive
cost. Each promotion across the Fermi level costs either zero or at
least the first positive cost. Thus it suffices to take the lesser
of twice that cost and the next distinct positive single promotion.

| $g$ | $\lvert k\rvert$ | Required $E-B_k$ | First positive cost | Next cost at least |
|---:|---:|---:|---:|---:|
| 10 | 8 | [0.199630, 0.241537] | 0.381966 | 0.763932 |
| 11 | 8 | [0.290453, 0.332360] | 0.381966 | 0.763932 |
| 11 | 12 | [0.146181, 0.188088] | 0.145898 | 0.291796 |
| 11 | 13 | [0.132249, 0.174156] | 0.145898 | 0.236067 |

Since $g(j-k)^2/V\le E-B_k<0.333$, we have $|j-k|<2$. Hence $k$
is positive, and $8$ cannot occur together with $12$ or $13$.
In the latter two sectors the minority spin can occupy only momentum
zero. Any other momentum would cost at least $0.381966t$. The
minority block of the projector is therefore supported on the
constant orbital. Its off-diagonal spin block has the form
$|v\rangle\langle 0|$, with $|0\rangle$ this orbital. Its diagonal
in position space vanishes because the spin points along the chosen
axis at every site. As the constant orbital never vanishes, $v=0$.
The two spin numbers are thus sharp. In every case $k=j$ since $j$
is the expectation of $k$.

Only $g=11$, $k=13$ survives. For $k=12$ the first promotion misses
the lower end of the reading interval by just $0.0002836t$ in total.
For $k=13$ all 26 spins are parallel. Promote one particle from
$(3,0)$ to a vacant $(2,2)$ or symmetry equivalents, in units of
$2\pi/10$. The energy per site becomes $-2.0939512163t$, within the
interval $(-2.09387817\pm0.00020953)t$. Undoing the promotion by
an orbital rotation lowers the energy, since the repulsive
interaction still vanishes. This stationary state is unstable.

The [real-space check](uniform_spin.py) gives a maximum entry below
$1.3\times10^{-15}$ in the imaginary-time derivative of the rotated
determinant. After the particle–hole transformation the mean fillings
are $0.13,0.87$. The number difference is sharp but the variance of
the total number is 26. This example was selected after examining the
drawing. It does not identify the initial state or alter the comparison
of the original searches.

### A conical spiral in Fig. 6(c)

The restriction to constant spin matters. At $n=13$ and $U/t=-10$
a spin vector of constant length and varying direction suffices.
Put $Q=(1,1)2\pi/10$, $\phi_x=Q\cdot x$. In the repulsive model
add the following local matrix to the hopping, in down-up order,

$$
 \begin{pmatrix}
 R\cos\phi_x & R\sin\phi_x+iA\\
 R\sin\phi_x-iA & -R\cos\phi_x
 \end{pmatrix}.
$$

In a basis diagonalizing the axial component, the rotating part
couples orbitals with momenta $k,k-Q$. Write $b_k,d_k$ for the
half-sum and half-difference of the two kinetic energies. The two
levels of this block are $b_k\pm w_k$ with
$w_k=\sqrt{(d_k-A)^2+R^2}$. Start at $(A,R)=(0.58,0.50)$ and
occupy the lowest 26 levels. Four blocks have both levels occupied
and 18 have one. Denote the latter set by $S$.

If $R>0$, stationarity of the sum of the occupied levels plus
$V(A^2+R^2)/g$ is equivalent to

$$
 \frac1V\sum_{k\in S}\frac1{w_k}=\frac2g,\qquad
 \sum_{k\in S}\frac{d_k}{w_k}=0.
$$

At self-consistency the local charge is $26/V$ and the local spin
opposes the applied field, with length $2\sqrt{A^2+R^2}/g$ in Pauli
units. The attractive energy per site is the sum of the occupied
levels divided by $V$, plus $(A^2+R^2)/g-13(100-13)g/V^2$.
The [calculation](compare_branches.py) solves these two equations
with `gaussianx.solvers.newton`. Independently, it fills the matrix
in position space and tests both the local charge and spin and the
full imaginary-time equation. This last test allows departures from
the assumed spiral.

At $g=10$ the solution is $A=0.5765419213$, $R=0.4941912341$,
with gap $0.1198445t$ between the occupied and empty levels. The
energy per site is $-1.97529919t$, within the drawing interval
$(-1.97528640\pm0.00020953)t$. After the particle–hole transformation
the mean fillings are $0.13,0.87$. The number difference is sharp and
the total number has variance $12.2623$. The [same occupied bands](2308_06700_conical.csv)
give stationary states at $g=8,9,11$ as well. The maximum absolute
entry of the imaginary-time derivative is below $2\times10^{-14}$ at
all four points. Increasing the radius by $0.1$ at fixed axial field
raises this residual above $0.004$ at all four. **Only the energy at
$g=10$ agrees with the drawing.**

The diagonal spiral and the polarized excitation were chosen after
inspecting the two remaining discrepancies. The search for a spiral
considered inequivalent integer wave vectors on the square, different
occupations and both planar and conical fields. The table gives the
selected example with three neighbouring checks. It is not a census
of stationary spirals.

The [pointwise examples](2308_06700_square_examples.csv) separate three
questions. The spin-mixed searches agree at 38 of 52 energies. The
piecewise choice of branches agrees at 50. For each of the 52 readings
there is an example of a stationary state, to the recorded tolerances,
if one allows the two further choices above. There are 25 ordinary
plane-wave determinants, 13 converged spin-mixed states, 12 states
with two orthogonal waves, one conical spiral and one polarized
excitation. For plane waves the Fock operator commutes with the
projector identically. For the other rows `residual` gives the
solver residual or the maximum entry of the imaginary-time derivative
as indicated by `check`. Several examples lie strictly above a known
trial energy. The last count says nothing about the reproducibility
of a search from random initial states.

### Two orthogonal spin waves in Fig. 6(c)

The four promotions described above are part of a single stationary
branch at $n=25$. Its choice was suggested by the drawn energies.
In the repulsive frame consider the one-body operator

$$
 K(h)=T+\frac{h}{\sqrt2}\left((-1)^x\sigma_z+(-1)^y\sigma_x\right),
 \qquad h\ge0.
$$

Fold momenta by $(\pi,0)$ and $(0,\pi)$. Write $a=2\cos k_x$,
$b=2\cos k_y$, where each component of $10k/(2\pi)$ runs from $-2$
to $2$. Put $z=h^2$ and

$$
 r=\sqrt{a^2b^2+z(a^2+b^2)/2},\qquad
 \omega_\pm=\sqrt{a^2+b^2+z\pm2r}.
$$

At each folded momentum the eight eigenvalues are
$\pm\omega_+,\pm\omega_-$, each twice. Indeed the kinetic term is
$-a\tau_z-b\nu_z$ and the two staggered signs act by $\tau_x,\nu_x$
on the two folding indices. Squaring $K$ leaves a scalar and three
pairwise anticommuting Pauli products. Their coefficients are $2ab$,
$-\sqrt2\thinspace ha$ and $-\sqrt2\thinspace hb$. The operator $\tau_x\nu_x\sigma_y$
anticommutes with $K$.

Occupy both states at $-\omega_+$ for each folded momentum. The band
energy per site is $-\overline{\omega_+}/2$, where the bar denotes
the average over the 25 momenta. Translation in either direction
followed by a spin rotation through $\pi$ preserves this projector.
Reality and interchange of the two axes therefore give constant
charge and a spin vector proportional to the applied field at each
site. Differentiating the band energy with respect to $h$ gives the
signed spin component along the field. Thus the equation for a
nonzero self-consistent field is

$$
 \frac1g=\chi(z),\qquad
 \chi(z)=\frac14\overline{
  \frac{1+(a^2+b^2)/(2r)}{\omega_+}}.
$$

Each term decreases strictly to zero. Use $h=0$ up to
$g_c=1/\chi(0)=4.02241615\ldots$ and the unique positive solution
above it. At self-consistency the spin length is $2h/g$. Removing
the field energy, adding the interaction and undoing the particle–hole
transformation gives the attractive energy per site

$$
 e=-\tfrac12\overline{\omega_+}+\frac{h^2}{g}-\frac{3g}{16}.
$$

For $g=1,\ldots,4$ the two bands overlap in energy. Following the
same folded momenta occupies $(\pm2,\pm2)$ in units of $2\pi/10$
in place of $(\pm3,0),(0,\pm3)$ for each spin. This is the unstable
stationary determinant above. At $g=0$ the ordinary free ground
state gives the published point. The continuation of the excited
determinant to zero would miss it.

For $g=5,\ldots,12$ the two bands are separated. An independent
[site-space calculation](compare_branches.py) fills the lowest
50 levels of $K(h)$, evaluates the Hubbard interaction, and checks
the Gaussian imaginary-time equation. At all twelve nonzero couplings
the [energy checks](2308_06700_double_q.csv) agree to $10^{-13}t$
per site. The largest entry of the imaginary-time derivative is below
$10^{-13}$. Repeating the construction with $h+0.1$ gives a derivative
above $0.008$ in every case.

All twelve energies agree with the drawing to within $0.000102t$ per
site. At $g=5,6$ they are $-2.24041812$ and $-2.44981489$. The
spin-mixed searches give lower values, $-2.2511955$ and $-2.4520514$.
For $g=7,\ldots,12$ the two calculations agree within $10^{-12}t$.
The agreement with the figure does not identify the initial state.

### A constrained minimum on the square

There is a variational characterization of the entire branch, including
the excited determinant at weak coupling. Impose two extra conditions in
the repulsive frame.

1. The spin vector is a sum of the three patterns $(-1)^x$, $(-1)^y$,
   $(-1)^{x+y}$ with mutually orthogonal vector coefficients. Any of
   the coefficients may vanish.
2. Each of the 25 folded momentum sectors has expected population two,
   including both spins.

Under these conditions the two-wave state minimizes the energy over
**all** Gaussian states with the specified mean populations. No
assumption on the spatial variation of charge or on anomalous
expectations is needed.

Indeed, write $\mathbf m_i$ for the spin vector in Pauli units. Use
the auxiliary field $\mathbf h_i=-g\mathbf m_i/2$, of constant length
$\sqrt z$. The charge bound of the preceding uniform-spin calculation,
together with completion of the square in the spin term, gives

$$
 \frac{E_{\rm att}}{V}\ge
 \frac{\mathrm{Tr}[(T+\mathbf h\cdot\boldsymbol\sigma)\gamma]}{V}
 +\frac zg-\frac{3g}{16},
$$

where $\gamma$ is the repulsive one-particle density matrix. Choose
spin axes so that the three staggered fields have coefficients
$A\sigma_z,B\sigma_x,C\sigma_y$ and $z=A^2+B^2+C^2$. The third
term anticommutes with the kinetic term and the first two fields.
Squaring the folded operator therefore gives the same formula for
$\omega_+$ with

$$
 r^2=a^2b^2+a^2 B^2+b^2 A^2 .
$$

Since the trace of each momentum block of $\gamma$ is two and
$0\le\gamma\le I$, its contribution is at least $-2\omega_+$.
At fixed $z$ the function $\omega_+$ is increasing and concave in
$r^2$. Move $C^2$ into $A^2$ and $B^2$, then average over interchange
of the two axes. The average of $\omega_+$ is largest when
$A^2=B^2=z/2$ and $C=0$. Hence the bound reduces to the preceding
formula for $e$. Its derivative in $z$ is $1/g-\chi(z)$, which gives
the stated minimum for every $g>0$. The constructed states attain
each inequality. At zero coupling use the kinetic bound alone.

The sector constraint is essential. The ordinary Fermi sea has the
same mean populations but leaves four folded sectors empty and puts
four particles in each of four others. It lowers the energy at
$g=1,\ldots,4$. A direct Fourier transform of the two-wave states
gives two particles in every folded sector to $10^{-13}$. No such
restriction is stated in the paper. This identifies one mechanism
for the energies in the plot and leaves open how the states were
prepared.

### Timings of the Gaussian calculation

[The timing program](../methods/hubbard_states.py) compares the same
inputs in double precision on an Apple M1 Ultra with JAX 0.12.1. The
[measurements](../methods/hubbard_states.csv) include a first call and
the median wall seconds of five repeated calls, including transfer of
the result to the host. The table gives the latter. The balanced test
uses twelve calls to the site solver and a batch of twelve in momentum
space, at $N_\uparrow=N_\downarrow=25$ and $U=-12,-11,\ldots,-1$.
Both return the energy, density, double occupancy and pair correlation.
The orbital tests compare trajectories over 30 fourth-order steps of
length 0.001 at $U=6$. They are deliberately truncated. The two velocity
residuals refer to different coordinates. Differences below refer to
the total energy and the largest entrywise change of the full covariance
at the same time.

| Calculation | Full (s) | Reduced (s) | Energy difference | Covariance difference |
| --- | ---: | ---: | ---: | ---: |
| Twelve couplings on the balanced square of side 10 | 0.02850 | 0.000257 | $5.7\times10^{-13}$ | — |
| Ring of length 40, 5 occupied orbitals per spin in the dual | 0.05994 | 0.001340 | $5.6\times10^{-13}$ | $2.8\times10^{-14}$ |
| Square of side 10, 25 occupied orbitals per spin in the dual | 0.16400 | 0.030881 | $7.3\times10^{-11}$ | $2.5\times10^{-13}$ |

Two comparisons separate the sources of the difference on the balanced
square.

1. When the full site covariance is required, the
   [earlier implementation](https://github.com/LionSR/gaussianx/blob/c2bdaaefdb63e0fb469f121ce9972910e1812661/src/gaussianx/models/hubbard_fgs.py)
   used dense Fourier matrices and diagonalized the full covariance.
   The paired momentum blocks are already pure. Expanding their inverse
   Fourier transforms by lattice displacement reduced the time from
   [0.15669 s](../methods/hubbard_states_before_fft.csv) to 0.02850 s.
   The first twelve calls took 1.396 s and 0.776 s, respectively.
2. When only the four observables are required, one can work directly
   with the momentum blocks. Twelve separate calls to that function
   took 0.000778 s. Batching them took 0.000257 s, with identical
   results in this run.

Both timing files use the same physical parameters and hence the
same run identifiers. Use a separate run directory for each library
revision. For spin imbalance the reduced calculation propagates occupied
orbitals and reorthogonalizes them to preserve the Slater constraint.

## Independent checks on the Monte Carlo references

The calculation in [projector.py](projector.py) is an independent JAX
implementation for the spin-balanced attractive Hamiltonian with real
hopping. A charge field couples identically to the two spin sectors.
With the same real trial orbitals in each sector the path weight contains
the square of a real determinant. The conditional distribution of one
field is sampled by a heat-bath update. The charge decomposition is
given in [Shi, Chiesa and Zhang, Appendix A](https://arxiv.org/abs/1504.00925).
The [implementation](../../src/gaussianx/models/hubbard_projector.py)
stabilizes the Slater frames by QR every six slices. The
[small-system tests](../../test/variational/test_hubbard_projector.py)
include an enumeration of field configurations.

The [settings](projector_analysis.py) specify the lattice sizes, projection
lengths, time steps, seed counts and sampling lengths. For example, the
following command selects one shard of the finer square calculation.

```sh
python projector.py --grid sizes --length 64 --dt 0.0125 --seeds 8 \
    --warmup 512 --samples 2048 --shard 0 128
```

Every row in `SETTINGS` in [projector_analysis.py](projector_analysis.py)
has the same interpretation. Use `--offset 8` with `--grid strong`.
After collecting all the experiment runs, `python projector_analysis.py
--from-runs` writes [the chain index](projector_chains.csv) and
[block means](projector_blocks/). Without that flag the program reads
the archived blocks, each covering 32 consecutive sweeps. The reduction
checks each chain against the declared parameters and seeds. Before
archiving, it also compares the block means with the independently
averaged time profiles in all three windows.

- On squares with $L=4,6,8,10$, the main estimate uses eight chains,
  projection length 64 and step 0.0125. The $L=12$ check for Kraus and
  Cirac uses four chains at length 64 and step 0.025. Each chain discards
  512 sweeps and retains 2,048. A weak random site potential of amplitude
  0.05 splits the shell of the starting determinant. It is absent from
  the Hamiltonian during projection.
- [The estimates](projector_estimates.csv) give the mean and standard
  error across chains. The 95% bars use the Student quantile with one
  fewer degree of freedom than the number of chains. For an energy ratio
  the two energy endpoints are transformed first, including zero as a
  possible minimum of the error. A split-chain diagnostic, the drift
  between halves and the change in passing from the central half of the
  path to its central quarter help assess sampling and edge effects.
- [The comparison between settings](projector_production.csv) keeps
  time-step, projection-length and sampling changes separate. The longer
  runs at $|U|\ge 10$ test sampling at length 32 and step 0.025.
  Sampling intervals alone cannot establish convergence in the presence
  of slow mixing or systematic projection errors. The tables for
  [Shi et al.](2308_06700_projector.csv) and
  [Kraus and Cirac](../kraus_hubbard/1005_5284_projector.csv) use the
  same raw estimates where the particle–hole transformation applies.

### Sampling checks and comparison with the drawings

The archive contains 4,080 independent chains in 584 groups with
common physical and sampling parameters. There are 16 chains on the
two rings and 4,064 on squares. The largest trace error is below
$4.64\times 10^{-9}$. The 100 estimates selected for the two papers
come from 96 interacting points at $L\le10$ and four at $L=12$.
Splitting each chain in half and using means over consecutive blocks
of 32 sweeps gives the classical split $\widehat R$. The largest
values are $1.123$ for the energy and $1.096$ for the double occupancy,
rounded up. They exceed 1.05 in 17 and 13 cases, respectively.
The largest value for the energy is at $L=10$, $n=25$ and $U/t=-12$,
where $n$ denotes the number of particles per spin.

The entries count changes larger than twice the standard error
of the difference. Compare the same chains for the first two rows.
For the remaining rows use distinct chains.

| Change | Energy per site | Double occupancy | Cases |
| --- | ---: | ---: | ---: |
| Second half of retained sweeps versus first half | 7 | 6 | 100 |
| Central quarter versus central half of the path | 10 | 12 | 100 |
| Halve step at length 32 | 8 | 35 | 100 |
| Halve step at length 64 | 6 | 42 | 96 |
| Length 32 to 64 at step 0.025 | 14 | 16 | 100 |
| Length 32 to 64 at step 0.0125 | 16 | 14 | 96 |
| Length 64 to 128 at step 0.025 | 1 | 1 | 40 |
| Longer sampling at length 32 and step 0.025 | 2 | 3 | 24 |

For each panel compare the 95% sampling interval with the reading
interval of the published marker. At $U=0$ use the free band
energy, the product value $d=\rho^2$ and no sampling error.
The table gives the number of nonempty intersections. The middle
column uses the point estimate alone. Each panel contains a different
observable or filling. These counts do not measure convergence of
the Gaussian calculation.

| Panel | Point estimate | Including sampling error | Readings |
| --- | ---: | ---: | ---: |
| 4(a), energy | 1 | 5 | 13 |
| 4(b), energy | 3 | 3 | 13 |
| 4(c), error relative to the reference | 4 | 21 | 52 |
| 4(d), error relative to the reference | 4 | 14 | 52 |
| 5(a), double occupancy | 25 | 31 | 52 |
| 5(b), double occupancy | 20 | 31 | 52 |

The separate estimates often miss the published values. For example,
the double occupancy varies appreciably with the step even at length
64. These pointwise intervals omit the systematic errors in the
projection and any numerical uncertainty in the published data.
The MPS data in the other panels are read directly from the paper.

### Variational inequalities for the published Monte Carlo curves

This check uses the [readings](published_2308_06700.csv) alone. Write
$g=-U/t$, $e_g=E_g/(Vt)$ and $d_g=\langle\sum_i n_{i\uparrow}n_{i\downarrow}\rangle_g/V$.
At fixed particle numbers use a ground state at $g$ as a trial at $g+1$
and conversely. This gives

$$
 d_g\le e_g-e_{g+1}\le d_{g+1}.
$$

In particular $e_{g-1}+e_{g+1}-2e_g\le0$. These inequalities require
neither differentiability nor a nondegenerate ground state.

On the $10\times10$ square all twelve adjacent pairs in Figs. 4(a)
and 5(a) satisfy the inequalities at the centres of their intervals.
At half filling the curves in Figs. 4(b) and 5(b) fail them at
$g=8,9,11$ even allowing for the drawing precision. The energy curve
alone gives second differences of at least $0.00734154$ and $0.00300736$
at $g=8,10$.

One can quantify the extra uncertainty needed to satisfy **all**
the adjacent inequalities simultaneously. Keep the $d$ intervals
fixed and enlarge each energy interval by $\delta$ on either side.
From $g=8,9$ we need

$$
 0.44602855-0.00014694
 \le e_8-e_9
 \le -4.52664632+4.96413250+2(0.00017691+\delta).
$$

Thus $\delta\ge0.004020805$. Equality suffices. Change the five
energy readings at $g=8,\ldots,12$ by
$(0.004197715,-0.004197715,0.001,0.001,-0.002)$, take $d_8$ at
its lower endpoint, and leave the other readings unchanged.
[The rational check](2308_06700_qmc_slopes.csv) verifies this witness.
The number is the least extra half-width for these inequalities.
The witness need not describe the Hubbard ground states. The test
cannot determine the unreported statistical errors of the simulations.

There is also a conditional test for all four sizes. Suppose the
Gaussian energies used in Figs. 4(c,d) were the minima $a_g$ per site
at the stated mean populations. Write $p_g=1\pm r_g$ for the two
possible ratios of negative energies compatible with the printed
absolute error $r_g$. If $a_g=p_g e_g$ and $e_g$ is a ground-state
energy per site, multiply the slope inequality by $p_gp_{g+1}>0$.
This eliminates both reference energies and gives

$$
 d_g p_g p_{g+1}
 \le a_g p_{g+1}-a_{g+1}p_g
 \le d_{g+1}p_gp_{g+1}.
$$

Each margin is affine in each variable separately. Its maximum on a
box of intervals occurs at a corner. A negative maximum excludes that
sign choice. The [table](2308_06700_ratio_slopes.csv) gives the size
of this violation in the scaled inequality, with zero if neither
side excludes the sign choice. Of 88 adjacent pairs at nonzero
couplings, 10 admit no choice. If the reference is required to lie
below the Gaussian energy at both points, 12 fail. This checks local
consistency and supplies no missing reference energies. A test with
affine energy of slope $1/5$ gives equality and detects either a sign
change or a change of slope to $0.21$.

Run `python reference_checks.py` to repeat these comparisons.

### Finite products and ground states

The [small-system comparisons](projector_checks.csv) separate the field
sampling from the finite time step. On two- and four-site rings at
$U/t=-4$ evaluate the transfer matrix in the fixed-number Fock space.
Write $K$ for the kinetic energy, $D=\sum_i n_{i\uparrow}n_{i\downarrow}$
and $B=e^{-\Delta\tau K/2}e^{-\Delta\tau U D}e^{-\Delta\tau K/2}$.
For each trial determinant $v$, the exact finite product at cut $j$ is

$$
 \frac{\langle v|B^{m-j} O B^j|v\rangle}{\langle v|B^m|v\rangle}.
$$

Use the same cuts as the sampled path, subtract the result for each
chain's own $v$ and form the error bar across chains. The denominator
must be independent of $j$. Holding the right state at the first cut
while advancing the left state spoils that check.

Eleven of twelve pointwise 95% intervals contain the finite product.
The exception is the two-site energy at the last cut, whose difference
is $0.002447t$ per site with half-width $0.002261t$. The six entries per
ring share the same chains. They are correlated tests.

Comparing instead with the ground state at the same coupling tests the
whole approximation. On the [four by four square](2308_06700_exact_square.csv),
all 14 energy intervals contain the result of exact diagonalization,
as do eight of the 14 double-occupancy intervals. At half filling the
length-64 calculation with $\Delta\tau=0.0125$ gives
$d=0.384675\pm0.000168$ against $0.384874$.
On both rings the energy intervals contain the ground energy and the
double occupancies fall below the ground-state values.

In [the comparison of settings](projector_production.csv), `time_step`
and `time_step64` subtract the result at step 0.025 from that at 0.0125
at lengths 32 and 64, respectively. The `length` and `length_fine` columns
subtract length 32 from length 64 at the two fixed steps 0.025 and 0.0125.
The `long` column subtracts length 64 from length 128 at step 0.025.
The two lengths used in any one difference have independent random keys.
All these differences are diagnostics. No extrapolation enters the figures.

### Time-step extrapolation as a check

The [step comparisons](projector_steps.csv) use the 96 interacting
points on the four squares of side at most ten. At each projection
length $\theta$, let $x_{\theta,a}$ denote the energy per site or the
double occupancy at step $a=0.0125$. At fixed physical length the
symmetric transfer product has a leading discretization error of
order $a^2$. If the measurement windows and the sampling reproduce
the same limit, the combination

$$
 y_\theta(a)=(4x_{\theta,a}-x_{\theta,2a})/3
$$

removes a term proportional to $a^2$. The measurement cuts are discrete
and the chains have finite length. We test the assumption with
$y_{32}(a)-y_{32}(2a)$ and check the remaining dependence on projection
length with $y_{64}(a)-y_{32}(a)$. Neither extrapolation replaces a
plotted estimate.

For a linear combination with coefficients $c_j$ of independent means
with standard errors $s_j$ from $n_j$ chains, put $v_j=(c_js_j)^2$.
Use variance $\sum v_j$ and the Welch–Satterthwaite approximation
$(\sum v_j)^2/\sum[v_j^2/(n_j-1)]$ for the degrees of freedom of a
pointwise Student interval. Combine repeated terms first. The three
coefficients of the step test in order of decreasing step are
$(1,-5,4)/3$. This accounts for the shared estimate at $2a$.
The intervals describe sampling variation alone. Of the 96 pointwise
95% intervals for the change of step, seven exclude zero in the energy
and nine in the double occupancy. For the length change eleven exclude
zero in each observable.

### Exact diagonalization on the square

On the periodic $4\times4$ square put $n=N_\uparrow=N_\downarrow$ and
$U=-4$. Restrict to zero momentum and even spin parity. Retaining
[inversion](2308_06700_exact_square_inversion.csv) or taking the
[trivial representation of the square group](2308_06700_exact_square.csv)
gives the following dimensions.

| $n$ | Even under inversion | Invariant under $D_4$ | $E/16$ | $d$ |
|---:|---:|---:|---:|---:|
| 4 | 52,542 | 13,382 | −1.6824713516 | 0.1456075599 |
| 8 | 2,593,773 | 650,759 | −2.8513659263 | 0.3848744393 |

The last two columns give the energy per site and the fraction of
doubly occupied sites from the smaller blocks. For the normalized
eigenvector $v$ also evaluate the variance of $H(-5)$ in $v$. Since
$H(-4)-H(-5)$ counts double occupancies, this gives the variance of
their total number. It is positive even though the variance of
$H(-4)$ is below $3\times10^{-24}$ in each case.

This is a consistency check on the symmetry reduction. Changing the
block changes $E/16$ by at most $6.1\times10^{-15}$, $d$ by at most
$2.3\times10^{-15}$ and the variance by less than $9\times10^{-14}$.
The eigenvector residuals are below $1.7\times10^{-12}$. The solver
uses the default seed zero. The two tables have the same physical
run identifiers. Their `sector` and `dimension` columns distinguish
the two symmetry reductions. On a fresh store, `python controls.py
--exact` uses $D_4$. The calculations below use this table.

### Why the symmetric sector suffices

For $U<0$ and equal spin numbers there is a ground state in the
sector used above. To see this, write the coefficients of a wave
function as a square matrix $X$ on two copies of the real one-spin
occupation basis. The Hamiltonian acts by

$$
 X\ \mapsto\ K X+X K-|U|\sum_i N_i X N_i ,
$$

where $K$ is the one-spin kinetic matrix and $N_i$ is the diagonal
matrix of site occupation. This map preserves adjoints, so one can
take a nonzero Hermitian ground matrix. Replace its eigenvalues by
their absolute values. This leaves the norm and kinetic energy
unchanged. In that eigenbasis each interaction sum contains
$\lambda_j\lambda_k|(N_i)_{jk}|^2$. Replacing the product by its
absolute value can only lower the energy. The positive semidefinite
matrix is therefore still a ground matrix.

Translations and the square group act by orthogonal conjugation
with the same signed permutation on both spins. Averaging the
positive matrix over this group preserves its strictly positive
trace. Taking its real part also preserves the trace and gives a real
symmetric ground matrix. Both particle numbers used here are even,
so exchanging the two spin blocks contributes the sign $(-1)^{n^2}=1$.
This proves existence in the retained sector. The numerical residual
checks the eigenvector equation. The identification of the smallest
eigenvalue still relies on the eigensolver.

### Checking Figs. 4 and 5 at all twelve attractions

The [diagonalizations](2308_06700_exact_curve.csv) use the symmetric
sector at both fillings for $g=-U/t=1,\ldots,12$. The largest residual
$\Vert Hv-Ev\Vert$ is below $6.6\times10^{-12}t$. Write $e<0$ for the
resulting energy per site at fixed **integer** populations and
$[G_-,G_+]$ for the Gaussian minimum at the same **mean** populations,
in units of $t$. At all 24 points $e\lt G_-$. Compare
$r_{\rm ED}=|1-G/e|$ with Fig. 4(c,d) and $d_{\rm ED}$ with Fig. 5(a,b).

| Particles per spin | Reported ratio above | Overlap | Below | Occupancy overlaps |
|---:|---:|---:|---:|---:|
| 4 | 12 | 0 | 0 | 7 of 12 |
| 8 | 9 | 0 | 3 | 5 of 12 |

At half filling the three ratios below the calculated interval occur
at $g=7,11,12$. The narrowest separation among the 24 comparisons is
$0.00004244$, after accounting for the coordinate uncertainty.
The [pointwise table](2308_06700_ed_comparison.csv) uses the reported
Gaussian procedure with a different reference. The reference energies
of the paper at this size and their statistical errors are unavailable.
A disagreement is therefore conditional on using the Gaussian minimum
and the numerical ground energy together. The eigenvector residual
does not by itself enclose the ground energy.

One can quantify how much either energy would have to change. Let
$[r_-,r_+]$ be the interval read from Fig. 4. Set $p=1\pm r$. If
$G$ and $e$ may each change by at most $\eta$, the equation
$G'=p e'$ is possible precisely when

$$
 \mathrm{dist}(p e,[G_-,G_+])\le(1+p)\eta .
$$

Indeed the two intervals expand by $\eta$ and $p\eta$. The least
allowance at fixed $p$ is the distance divided by $1+p$. On either
side of the zero set this quotient increases away from the zero set,
since $e,G_-,G_+<0$. Evaluate it on both allowed intervals for
$p$, taking zero if an interval meets the zero set. The smaller
value is `minimum_common_shift`. For the energies $-4/5,-1$ the
ratio is $1/5$. Replacing it by $3/10$ or $1/10$ requires $1/17$
or $1/19$, respectively. The [rational calculation](reference_checks.py)
checks both cases.

At quarter filling and $g=7$, $r_{\rm ED}=0.02158371$ and the drawing
gives $0.02306214\pm0.00000147$. The common allowance must reach
$0.0016444t$ per site. At half filling and $g=12$, the corresponding
values are $0.00842876$ and $0.00583989\pm0.00000147$, requiring
$0.0082708t$ per site. This test does not infer a Monte Carlo energy
from a ratio.

The same eigenvectors test the [projector calculations](projector_steps.csv).
At length 64 and step 0.0125, all 24 energy intervals and 21 of 24
occupancy intervals contain the respective diagonalization results.
After cancellation of the quadratic step term these counts are
23 and 24. The missed energy is at half filling, $g=11$, where the
extrapolated value is $-5.901849\pm0.002413$ and the eigenvalue per
site is $-5.904438$. These are pointwise 95% sampling intervals. The
cancellation can increase the statistical error. Its apparent success
for the occupancy does not establish a uniform bound on the step error.

### SAFIRE and exact diagonalization

A comparison at $U=-4$ on the periodic $4\times4$ square uses
[SAFIRE 1.0](https://github.com/SFQMC/SAFIRE/tree/f80d1e5f5c91c2ef6a806285b6a080356fda9318)
and its Python package `safiretools` as optional external programs.
[The driver](safire_reference.py) checks the hopping and interaction
against gaussianx before writing the input. SAFIRE evolves a population
of walkers, measures a mixed energy and estimates double occupancy by
back propagation. The JAX calculation samples an entire path. The table
compares complete runs at the same time step and the same initial
orbitals. The algorithms use different sampling budgets.

[The recorded times](2308_06700_projector_timing.csv) are medians over four
seeds on one x86-64 CPU core. Each program ran as a separate process,
alternating their order between seeds. Elapsed time includes interpreter
startup, input, output and any compilation on a shared JAX cache. The
parenthesized uncertainties in energy per site are standard errors of
the four values, in the last quoted digits.

| Particles per spin | JAX (s) | SAFIRE (s) | JAX energy | SAFIRE energy | [QuSpin energy](2308_06700_exact_square.csv) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 32.29 | 95.54 | −1.682350(235) | −1.667079(108) | −1.68247135 |
| 8 | 42.13 | 173.96 | −2.851170(742) | −2.816830(8359) | −2.85136593 |

The JAX settings are length 32, step 0.025, 512 discarded and 2,048
retained sweeps. SAFIRE uses 256 walkers at step 0.025 with 640
equilibration and 6,400 measurement steps. The back-propagation
lengths are 40, 80 and 160 steps. To repeat the timings, choose an
empty directory for `root`. For $j=0,\ldots,7$, select `--paired --point j`
in `safire_reference.py`. In `projector.py` select `--grid squares --point p`
with $p=3+12\lfloor j/4\rfloor$, `--seeds 1`, offset $j\bmod4$, and
the settings above. Pass the same `--root` to both. The timing reader
accepts one line per file named `j-jax.time` or `j-safire.time`, written
with GNU time format `paired %e %U %S %M`. Select the directory with
`--timings` when collecting the separate controls.

[The trial-state checks](2308_06700_safire.csv) include the default
calculation and the `--controls`, `--trial` and `--shell` grids of
`safire_reference.py`. Use `--collect` on the same store to recover
the table. Rows with `control_only` or a failed `physical_range` check
are retained for diagnosis. Three back-propagation lengths in the same
run are correlated. Count each energy once.

Changing the trial state has a large effect. The `shell` trial sums
the paired determinants obtained by choosing three orbitals out of the
fourfold or sixfold open shell, retaining all occupied core pairs.
With 256 walkers, 400 equilibration steps and 2,400 measurement steps,
three seeds give energies per site $-1.682199(142)$ and $-2.850954(168)$.
The double occupancies at 80 back-propagation steps are $0.145821(683)$
and $0.385164(252)$, compared with $0.14560756$ and $0.38487444$ from
diagonalization. The change in the zeros of the trial overlap is one
possible explanation for the improvement. The test does not isolate a
cause or establish a general ranking of sampling algorithms.
