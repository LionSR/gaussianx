# Two spin tests for mixtures of fermionic Gaussian states

Use two fermionic spin modes per site and set $2\mathbf S_i=c_i^\dagger\boldsymbol\sigma c_i$. The experiments measure the connected product of $2S^z$ on two different sites. **Spin isotropy** identifies this product with

$$
 C_{ij}=\frac43\big(\langle\mathbf S_i\cdot\mathbf S_j\rangle
       -\langle\mathbf S_i\rangle\cdot\langle\mathbf S_j\rangle\big).
$$

Zero magnetization alone does not give this identity. The tests below concern a convex mixture of physical, parity-preserving Gaussian states. The components can be paired, thermal or spin polarized. Averaging the single determinants of [Cruz, Cirac and Wild, Eq. (13)](https://arxiv.org/abs/2611.19313v1) over spin rotations gives such a mixture. A coherent superposition in Eq. (14) need not obey either bound.

| Experiment | Combination | Measured | Upper corner | Gaussian lower bound |
|---|---|---:|---:|---:|
| [Bloch, Fig. 2a](https://arxiv.org/abs/2412.17801v2), $T/t=0.287677$ | $B$ | −0.424449 | −0.393305 | $-1/3$ |
| [Greiner, Fig. 3d](https://arxiv.org/abs/2502.00095v2), half filling | $Q$ | −0.238802 | −0.217023 | $-571/3000$ |
| [Bloch with diagonal hopping, Fig. 2A and B](https://arxiv.org/abs/2612.33146v1), $\delta=+0.0106$ | $Q$ | −0.2129 | −0.2087 | $-561/3000$ |

In each case we restore the signs of the spin products before taking the linear combination. The upper corner uses the upper endpoint of each signed measurement. The test is exploratory. The intervals can be correlated and the rectangle has no assigned joint confidence level. The spatial weights are assumptions. A different imaging mask or site-dependent weights can change the bounds.

## A quadratic inequality

Let $A$ be real symmetric and positive semidefinite. Suppose $3|A_{ij}|\le A_{ii}+A_{jj}$ for $i\ne j$. Counting both orientations of each bond, one has

$$
 \sum_{i\ne j} A_{ij} C_{ij} \ge -\frac{\mathrm{tr}\,A}{3}.
$$

To see this, in one Gaussian component write $P_{ij,ab}=\langle c^\dagger_{jb}c_{ia}\rangle$, $F_{ij,ab}=\langle c_{ia}c_{jb}\rangle$, $\mathbf m_i=2\langle\mathbf S_i\rangle$ and $R_{ij}=\|P_{ij}\|_F^2+\|F_{ij}\|_F^2$. The one-body Nambu density satisfies $0\le G\le I$. Taking the trace of $G^2\le G$ on the two particle indices of site $i$ gives $\sum_j R_{ij}\le\mathrm{tr}\,P_{ii}$. Since $2\|P_{ii}\|_F^2=(\mathrm{tr}\,P_{ii})^2+|\mathbf m_i|^2$, it follows that

$$
 |\mathbf m_i|^2+2\sum_{j\ne i}R_{ij}\le 1.
$$

For $i\ne j$, Wick contraction and the Pauli matrix identity give

$$
 4\langle\mathbf S_i\cdot\mathbf S_j\rangle-\mathbf m_i\cdot\mathbf m_j
 =\|P_{ij}\|_F^2-2|\mathrm{tr}\,P_{ij}|^2
   +\langle F_{ij},2F_{ij}^{T}-F_{ij}\rangle_F .
$$

The absolute value of the right side is at most $3R_{ij}$ by Cauchy–Schwarz. On averaging over the mixture the connected product replaces $\mathbf m_i$ by $\mathbf m_i-\mathbb E\mathbf m_i$ in the spin-vector term. Its full quadratic form is nonnegative, and centering can only decrease the mean squared length. Subtract the diagonal and apply the site inequality to obtain

$$
 3\sum_{i\ne j} A_{ij} C_{ij}+\mathrm{tr}\,A
 \ge 2\sum_{i<j}(A_{ii}+A_{jj}-3|A_{ij}|)\,\mathbb E R_{ij}\ge0 .
$$

[GaussianX](../../src/gaussianx/observable/microscope.py) implements the corresponding bound for $A=W^T W$ in `gaussian_spin_form_lower_bound`.

## Five distances in the Bloch experiment

Take the 145 lattice sites $x^2+y^2<49$, consistent with the region in [Fig. S5](https://arxiv.org/pdf/2412.17801v2#page=17). Let $W$ contain every translate of the product mask $(1,2,1)^T(1,2,1)$ restricted to these sites, including translates meeting the boundary. The diagonal of $W^TW$ is 36. For squared distances $d=1,2,4,5,8$ the entries are $k_d=24,16,6,4,1$, respectively, and vanish otherwise. Thus $3\max k_d=72$ and the inequality applies.

Let $C_d$ be the mean over the $M_d$ ordered pairs at squared distance $d$. There are $528,504,476,912,428$ such pairs, respectively. All directions in each of these shells are equivalent under the symmetries of this region. The test is

$$
 B=\frac{\sum_d M_d k_d C_d}{36\cdot145}\ge -\frac13.
$$

Across [119 profiles](square/bounds.csv), 39 central values fall below the bound. Taking all five upper endpoints leaves 21, or 10 after doubling every width. For the example in the table, see lines 2334–2338 in the [Edmond release](https://edmond.mpg.de/api/access/datafile/334585?format=original). Temperature identifies the profile and does not enter the inequality.

## Two distances in the Greiner experiment

Write $Q=C_{10}+C_{11}/2$, where the subscripts now give the displacements $(1,0)$ and $(1,1)$. The [Fig. 3d table](cooling/source.csv) gives $C_{10}=-0.35630\pm0.01376$ and $C_{11}=0.23499\pm0.01603$. Let $D$ be the zero-diagonal matrix of the corresponding weights on ordered pairs, so $Q=\sum D_{ij}C_{ij}$. For a region of $n$ sites we apply the inequality to $A=nD+aI$. It suffices that $A$ be positive semidefinite and $3nD_{ij}\le2a$. Then $Q\ge-a/3$.

The [preprint, Methods D](https://arxiv.org/pdf/2502.00095v2#page=19) specifies radius five. The caption of [Fig. 3c in the journal](https://doi.org/10.1038/s41586-025-09112-w) says three. For every disk of radius five the two conditions hold with $a=571/1000$. They also hold at radius three with $a=613/1000$, still separating the upper corner from the bound. In each shell we allow uniform weight per bond or equal weight for each direction followed by uniform weight within a direction. The conditions are convex in $D$, so it suffices to check the four extreme choices.

The disk centre can be reduced to $0\le y\le x\le 1/2$. [`square_disk_cover`](../../src/gaussianx/lattice.py) divides the half-unit square into $32\times32$ boxes, bounds each squared distance by its extrema at the corners, and includes every subset of sites with undecided membership. It treats the origin separately. This covers open and closed disks, possibly with extra windows. The [check](bounds.py) considers 64 windows at radius five and 31 at radius three.

## The same two distances with diagonal hopping

[Qiu et al.](https://arxiv.org/abs/2612.33146v1) evaluate their correlations in a disk of radius 6.5. For all 203 windows of the cover the two conditions hold with $a=561/1000$, so $Q\ge-0.187$. With $a=560/1000$ the check fails for four of the 812 matrices, because it needs a margin of 0.0002. With $a=559/1000$ eighteen of them are no longer positive definite. The [digitized values](kinetic_magnetism/measured.csv) of Fig. 2A and B stay below this bound at the upper corner for the five settings with $-0.03<\delta<0.03$, and nowhere else. The bound does not apply to the [signed sum](kinetic_magnetism/README.md) of Gaussian operators that gives the exact thermal state, because these operators are not density matrices.

## Certificate

To verify positivity, approximate a Cholesky factor of $A-0.0002I$, multiply it by $s=2^{22}$ and round to an integer matrix $L$. Check strict diagonal dominance with positive diagonal of $s^2A-LL^T$ using integers, rounding each diagonal entry down and allowing a unit for each rounded off-diagonal entry. This proves positivity independently of floating-point accuracy.
