# Gaussian minima in a Hubbard trap

For a fixed chemical potential a small residual in the gap equation leaves
open the possibility of a second solution with lower energy. We first
consider attraction, then give bounds for normal states and for
repulsion. Let

$$
 H=\sum_{ij\sigma}h_{ij}c_{i\sigma}^\dagger c_{j\sigma}
       -g\sum_i n_{i\downarrow}n_{i\uparrow}, \qquad g>0.
$$

Here $h$ is real symmetric on a connected graph of $V$ sites and includes
the external potential. We minimize over even quasifree states at zero
temperature. We will enclose the minimum, the mean particle number $N$ and
the pairing per particle

$$
 P=\frac1N\sum_{ij\sigma\tau}
        |\langle c_{i\sigma}c_{j\tau}\rangle|^2
$$

when $N>0$. Both spin orders occur in this sum. The potential is held fixed
throughout the proof. For a periodic lattice with a prescribed mean particle
number see [the occupation number argument](hubbard_minimum.md).

## A two-site example

Install the `certify` extra. The two sites below have a common potential
$77/80$ and hopping $-27/80$. In the bonding and antibonding orbitals the
occupations per spin are $4/5$ and $1/2$, and the pair amplitudes are
$2/5$ and $1/2$. Thus the local fields on either site are $13/20$ and
$9/20$. One can check the minimum using decimal input.

```python
from decimal import Decimal
from gaussianx.models.hubbard_equilibrium import trapped_gaussian_bounds

b = trapped_gaussian_bounds(
    [["0.9625", "-0.3375"], ["-0.3375", "0.9625"]],
    "2",
    [["0.65", "0.65"], ["0.45", "0.45"]],
)
assert b.energy_lower <= Decimal("-0.2") <= b.energy_upper
assert b.number_lower <= Decimal("2.6") <= b.number_upper
assert 130 * b.pairing_lower <= 41 <= 130 * b.pairing_upper
```

For larger systems `singlet_gibbs` and `singlet_fields` give trial fields.
The test can fail, for example when a zero mode prevents a strict contraction.
Such a failure gives no lower bound on the error in the trial solution.

## From a local test to a global minimum

For real fields $z=(x,f)$ let $X$ and $F$ denote the diagonal matrices with
entries $x_i$ and $f_i$. Put

$$
 K(z)=\begin{pmatrix}h-gX&gF\\gF&-h+gX\end{pmatrix},\qquad
 \Phi(z)=\mathrm{Tr}\,h+g\left(\|z\|^2-\sum_i x_i\right)
                    -\mathrm{Tr}\,K(z)_+ .
 \tag{1}
$$

Here $\mathrm{Tr}\,K_+$ sums the positive eigenvalues with multiplicity.
The minimum of (1) is the Gaussian minimum. We use
[Bach, Lieb and Solovej, §III, Theorem 3.4 and Lemmas 3.6 and 3.11](https://arxiv.org/pdf/cond-mat/9312044).
In their particle-hole symmetric convention the one-particle matrix including
the chemical potential is $h-gI/2$. One can subtract its mean diagonal
entry from the hopping and absorb it into the chemical potential.
Their local fields are $d=x-\tfrac12$ and, up to a common sign, $f$.
The spectrum of $K$ occurs in opposite pairs, so the trace term is
$-\tfrac12\mathrm{Tr}|K|$.

For the constant in (1), Wick's rule gives the local double occupancy
$\rho_i^2-|\mathbf s_i|^2+|\alpha_i|^2$, with $\rho_i$ half the local
density, $\mathbf s_i$ the spin expectation and
$\alpha_i=\langle c_{i\downarrow}c_{i\uparrow}\rangle$. Completing the square
in $\rho_i,\alpha_i$ introduces the fields $x_i,f_i$. At fixed real fields
the resulting one-body energy in the block
$(c_\downarrow,c_\uparrow^\dagger)$ is
$\mathrm{Tr}(h-gX)-\mathrm{Tr}(K G)$, with $0\le G\le I$.
The positive spectral projector $\Pi(K)$ maximizes $\mathrm{Tr}(K G)$
and gives zero spin when $K$ is invertible. This explains the choice of
projector and the spin factor in (1).

Two facts from the cited lemmas will be useful.

1. Replacing the pair field by its absolute value cannot raise the energy,
   even for a complex pair field.
2. On $f_i\ge0$, (1) is convex in the new variables
   $(d_i,\eta_i)=(x_i-\tfrac12,(x_i-\tfrac12)^2+f_i^2)$
   on the convex set $\eta_i\ge d_i^2$.

Write

$$
 T(G)_i=\left(\frac{1-G_{ii}+G_{i+V,i+V}}2,G_{i,i+V}\right),
 \qquad \mathcal T(z)=T(\Pi(K(z))).
$$

On a ball of radius $r$ around $z_0=(x_0,f_0)$ with $f_0\ge0$, suppose
$K$ has a gap about zero and

$$
 \|\mathcal T(z_0)-z_0\|\le e,\qquad
 \sup_{\|z-z_0\|\le r}\|D\mathcal T(z)\|\le q<1,\qquad
 e<(1-q)r.
 \tag{2}
$$

Then the ball maps into itself and contains a unique fixed point $z_*$,
at distance at most $\ell=e/(1-q)$ from $z_0$. Differentiation gives
$\nabla\Phi=2g(z-\mathcal T(z))$, so $\nabla^2\Phi\ge2g(1-q)I$.
The point $z_*$ is a strict local minimum. Taking the absolute value of
its pair field stays in the ball, hence this field is already nonnegative.
The change of variables in the second fact is a homeomorphism, including
at $f_i=0$. A strict local minimum of a convex function is its unique
global minimum. This also rules out a continuous degeneracy in the real
nonnegative fields whenever (2) holds. Lemmas 3.6 and 3.8 give the remaining
common phase freedom, which leaves both $N$ and $P$ invariant.

## Verifying the local test

We give details to separate the numerical diagonalization from the proof.
Norms of fields are Euclidean. Norms on spaces of matrices are Frobenius
norms unless marked with a subscript $\mathrm{op}$. For symmetric matrices
with distance at least $s$ from zero in their spectra,

$$
 \|D\Pi(A)\|\le\frac1{2s},\qquad
 \|D\Pi(A)-D\Pi(B)\|\le\frac{\|A-B\|_{\mathrm{op}}}{s^2}.
 \tag{3}
$$

Indeed, differentiate the symmetric resolvent integral
$\Pi(A)=I/2+(2\pi)^{-1}\int_{\mathbb R}(A-itI)^{-1}\,dt$.
The derivative has two resolvents. Their difference at $A$ and $B$
introduces a third resolvent by the resolvent identity. Integrating
$(s^2+t^2)^{-1}$ and $2(s^2+t^2)^{-3/2}$ gives the bounds, with the
factor $2/\pi$ in the second bound relaxed to one.
Also $\|DT\|=1/\sqrt2$ on symmetric matrices,
$\|DK\|=\sqrt2 g$ and $\|DK(z)[v]\|_{\mathrm{op}}\le g\|v\|$.

Let $Q,\Lambda$ be a floating point eigenbasis and ordered diagonal
matrix for $K_0=K(z_0)$, with $V$ positive and $V$ negative eigenvalues.
Set

$$
 \delta=\|Q^TQ-I\|_F<1,\quad b=\delta(2+\delta),\quad
 \epsilon=\|K_0-Q\Lambda Q^T\|_F+b\|\Lambda\|_{\mathrm{op}}.
$$

The orthogonal polar factor $W$ of $Q$ satisfies $\|Q-W\|_F\le\delta$,
by comparison of singular values. Thus $B=W\Lambda W^T$ lies within
$\epsilon$ of $K_0$. Write $d_0=\min_i|\lambda_i|$ and require
$s=d_0-\epsilon-gr>0$. This gives the gap in (3) on every segment
from $B$ to $K(z)$ in the ball. With $\widehat G=Q_+Q_+^T$, where $Q_+$
retains the positive columns, (3) gives

$$
 \|\Pi(K_0)-\widehat G\|_F\le E_0=b+\frac{\epsilon}{2s},
 \qquad e=\|T(\widehat G)-z_0\|+\frac{E_0}{\sqrt2}.
$$

To bound the derivative, define a vector $v_{ij}$ for each
$\lambda_i<0<\lambda_j$. At site $p$ its two entries are

$$
 \left(-Q_{pi}Q_{pj}+Q_{p+V,i}Q_{p+V,j},
        Q_{pi}Q_{p+V,j}+Q_{p+V,i}Q_{pj}\right).
$$

In the orthogonal basis $W$ the divided differences of the step
function give $DT\,D\Pi(B)\,DK$ by the following Gram sum with $W$
in place of $Q$,

$$
 J(Q)=g\sum_{i,j}\frac{v_{ij}v_{ij}^T}{\lambda_j-\lambda_i}.
$$

For a proposed upper bound $s_0$ we verify
$\|I-C(s_0 I-J(Q))C^T\|_F<1$. A floating point inverse Cholesky factor
supplies $C$. The inequality implies invertibility of $C$ and positive
definiteness of $s_0 I-J(Q)$. Each conjugation by $Q$ differs in norm
from the corresponding conjugation by $W$ by at most $b$ and has norm
at most $(1+\delta)^2$. The intervening divided differences have norm
at most $1/(2d_0)$. Replacing both conjugations and using (3) yields

$$
 q=s_0+\frac{gb(1+(1+\delta)^2)}{2d_0}
           +\frac{g(\epsilon+gr)}{s^2}.
$$

## Bounds on observables

Write $\widehat\Phi$ for (1) at $z_0$ using the positive entries of
$\Lambda$ in the spectral sum. The sum of the top $V$ eigenvalues is
$\sqrt V$-Lipschitz in Frobenius norm by the variational principle.
Strong convexity on the ball bounds the improvement by
$\|\nabla\Phi(z_0)\|^2/(4g(1-q))$. It follows that

$$
 \widehat\Phi-\sqrt V\epsilon-ge\ell
 \ \le\ \Phi(z_*)\ \le\ \widehat\Phi+\sqrt V\epsilon .
$$

By (3), $\|\Pi(K(z_*))-\widehat G\|_F\le a=E_0+g\ell/(\sqrt2 s)$.
Thus $N$ differs from twice the sum of the first field of $T(\widehat G)$
by at most $\sqrt{2V}\,a$. The quantity $\sqrt{NP}$ differs from
$\sqrt2\|\widehat G_{12}\|_F$ by at most $a$, since the two off-diagonal
blocks contribute equally. Intersect the interval for $\sqrt{NP}$ with
the nonnegative axis before squaring and divide by the positive interval
for $N$.

All inequalities are checked with 192-bit real balls using
[Arb in python-flint](https://python-flint.readthedocs.io/).
The function rounds endpoints outwards to fourteen decimal places.
Floating point linear algebra proposes $Q,\Lambda,C,s_0$ only.

## How much energy would a nonzero pairing cost?

There is a separate estimate for a nearly self-consistent **normal** trial
state. It is useful when a nonzero measured pairing might reflect an
incompletely converged state. The estimate below applies to arbitrary
quasifree states, including those with unequal spin populations or triplet
pairing. It does not require the global minimizer to be known.

In this section take the interaction to be $u\sum_i n_{i\downarrow}n_{i\uparrow}$
with either sign, and set $g=|u|>0$. Let $x$ be a trial density per spin,
$A=h+u\,\mathrm{diag}(x)$,
$L=|A|$, and let $P_0$ project onto the negative spectrum of $A$.
Suppose $L\ge s I$ with $s>0$. Occupy $P_0$ for both spins to obtain a
determinant of energy $E_0$, mean number $N_0=2\mathrm{Tr}\,P_0$ and
density per spin $\rho_0=\mathrm{diag}(P_0)$. Write
$e=\|x-\rho_0\|$. In formulas involving spin matrices, $A,L,P_0$ act
identically on both spins.

For a competing state put $\gamma_{ij}=\langle c_j^\dagger c_i\rangle$,
$F_{ij}=\langle c_i c_j\rangle$ in combined spin and site indices,
$Y=\gamma-P_0$ and $D=\mathrm{Tr}(AY)$. Here $D$ is a one-body excitation
energy. Since the generalized density matrix is a positive contraction,
$FF^\dagger\le\gamma-\gamma^2$. Taking diagonal entries in
an eigenbasis of $A$ gives

$$
 D\ge\mathrm{Tr}\,L(Y^2+FF^\dagger).
 \tag{4}
$$

Indeed $Y^2+\gamma-\gamma^2$ has diagonal entries $\gamma_{aa}$ at
unoccupied levels and $1-\gamma_{aa}$ at occupied levels. In particular
$D\ge s|N-N_0|$ and $D\ge sNP$. If $P\ge p>0$ these imply
$D\ge D_0=sN_0p/(1+p)$.

To control the local terms, diagonalize $A$ in a real orthonormal basis
$U$ with eigenvalues $\lambda_a$. Put

$$
 R_{ij}=g\sum_{ab}
 \frac{U_{ia}U_{ib}U_{ja}U_{jb}}{|\lambda_a|+|\lambda_b|},
 \qquad q=\lambda_{\max}(R).
$$

For any complex matrix $M$ on the sites,

$$
 g\sum_i |M_{ii}|^2\le
 q\sum_{ab}(|\lambda_a|+|\lambda_b|)|(U^TMU)_{ab}|^2.
$$

This is the squared norm bound for the linear map taking the weighted
entries on the right to $\sqrt g\,\mathrm{diag}(M)$. Its Gram matrix on
the target space is $R$. Apply it to the spin blocks of $Y$ and $F$.
The change of local density $\delta\rho$ is the average of the two
diagonal spin contributions. More precisely the local spin block of
$Y$ is $\delta\rho_i I+\mathbf s_i\cdot\boldsymbol\sigma$ and has squared
Frobenius norm $2(\delta\rho_i^2+|\mathbf s_i|^2)$. The local block of $F$
has squared Frobenius norm $2|\alpha_i|^2$. The resulting factor $1/2$
cancels the factor two from summing the two weights since
$Y$ is Hermitian and $F$ is antisymmetric. Hence by (4),

$$
 g(\|\delta\rho\|^2+\|\mathbf s\|^2+\|\alpha\|^2)\le qD .
$$

Wick's rule now gives

$$
 \begin{aligned}
 E-E_{\min}&\ge E-E_0\\
 &=D+u(\|\delta\rho\|^2-\|\mathbf s\|^2+\|\alpha\|^2)
     +2u\langle\rho_0-x,\delta\rho\rangle\\
 &\ge (1-q)D-2e\sqrt{gqD}.
 \end{aligned}
$$

When $q<1$ and the last expression is positive at $D_0$, it is increasing
for $D\ge D_0$. This gives the bound returned by `normal_gaussian_bounds`.

Even without a prescribed threshold, completing the square gives

$$
 0\le E_0-E_{\min}\le b_0=\frac{gqe^2}{1-q},\qquad
 E_0=2\sum_{\lambda_a<0}\lambda_a-u\|x\|^2+ue^2 .
$$

At the minimum $E-E_0\le0$, so $D\le4b_0/(1-q)$. With
$b_1=4b_0/((1-q)s)$ we get $|N-N_0|\le b_1$ and $P\le b_1/(N_0-b_1)$
when the denominator is positive. These bounds concern the full
variational problem even though the trial has no pairing.

For the dimer with diagonal $0.7$, hopping $-1$ and attraction $g=1$ the
normal solution has $q=25/48$ and $s=4/5$.

```python
from decimal import Decimal
from gaussianx.models.hubbard_equilibrium import normal_gaussian_bounds

cost = normal_gaussian_bounds([[0.7, -1], [-1, 0.7]], "-1", [0.5, 0.5], "0.01")
assert cost.excess_lower > Decimal("0.00759")
```

To verify the inequality we use the same polar factor comparison as
above, now for $A$. For $B=W\Lambda W^T$ the Gram matrix evaluated with
$Q$ in place of $W$ needs an increase of at most
$gb(1+(1+\delta)^2)/(2d_0)$ in its upper bound. This follows by replacing
one of the two conjugations at a time. To transfer the result from $B$
to $A$, note that $\||A|-|B|\|_F\le\|A-B\|_F$. Indeed in the respective
left and right eigenbases this is the scalar inequality
$||a|-|b||\le|a-b|$ on each entry. Thus $|A|\ge(1-\epsilon/d_0)|B|$,
so dividing the bound by $1-\epsilon/d_0$ suffices. For $e$ we add
$b+\epsilon/(2s)$ to the trial projector's diagonal mismatch, using
$s=d_0-\epsilon$.

## Repulsion and spin-singlet pairing

Here $u>0$ and the potential is fixed. Dropping the anomalous matrix at
fixed $\gamma$ lowers the energy by $u\sum_x|\alpha_x|^2$. Thus the minimum
can be attained by a normal state, as in
[Bach, Lieb and Solovej, Theorem 2.11 and §IV.a](https://arxiv.org/pdf/cond-mat/9312044).
Since the interaction is only positive semidefinite, this observation
alone does not exclude nonlocal pairing. We give two further tests.

**Consecutive particle numbers.** In an eigenbasis of $\gamma$, occupy
each orbital independently with its occupation probability $p_j$.
The mean Slater determinant energy is the normal Gaussian energy by
Wick's rule. If the original state minimizes the energy, every determinant
in this ensemble must therefore minimize it. But $F\ne0$ implies
$\mathrm{rank}(F)\ge2$ by antisymmetry. Since
$FF^\dagger\le\gamma(1-\gamma)$, at least two of the $p_j$ lie strictly
between zero and one. Choosing neither, one, or both of these orbitals
requires degeneracy of the minima at three consecutive particle numbers.
This argument uses the freedom to vary particle number.

**A quantitative bound.** Write $M_x=(FF^\dagger)_{xx}$ for the two by
two spin block. Then every even quasifree state satisfies

$$
 E-E_{\min}\ge u\sum_x|\alpha_x|^2+
                  \frac{u}{2V-1}\sum_x\det M_x .
 \tag{5}
$$

To see this, let $\phi_j(x)$ be the two-component spinor of orbital $j$
at site $x$. The coefficient of the product of occupations $j,k$ in a
determinant's energy is
$u\sum_x|\det(\phi_j(x),\phi_k(x))|^2$. Partition the $2V$ orbitals
uniformly at random into disjoint pairs. For each pair occupy $j$ when
$a<p_j$ and $k$ when $a>1-p_k$, using an independent uniform random
variable $a$ per pair. This leaves the one-body energy unchanged on
average. The joint occupation for a paired $j,k$ decreases by

$$
 p_jp_k-\max(0,p_j+p_k-1)
   =\min(p_jp_k,(1-p_j)(1-p_k))
   \ge p_j(1-p_j)p_k(1-p_k).
$$

Each pair occurs with probability $1/(2V-1)$. By the Cauchy–Binet
formula the resulting saving is at least
$u\sum_x\det[\gamma(1-\gamma)]_{xx}/(2V-1)$, where the determinant
is taken on the local spin block. Monotonicity of the determinant
on positive matrices gives (5).

For spin-singlet pairing each $M_x$ is a scalar matrix. Consequently
$\sum_x\det M_x\ge(\sum_x\mathrm{Tr}\,M_x)^2/(4V)=N^2P^2/(4V)$.
This excludes any nonzero singlet pairing at a minimum. More generally,
where there is pairing in a minimizing state, $M_x$ must have rank one.
If $\gamma$ is spin diagonal in a common spin basis, the factor
$1/(2V-1)$ in (5) can be replaced by one. Use the same uniform random
variable for all orbitals, assigning the two opposite inequalities to
the two spins. Equal-spin pairs have zero interaction coefficient and
every opposite-spin pair now contributes to the saving.

## Comparing trial states at different particle numbers

For a fixed particle number a collinear determinant or a product of
[orthogonal geminals](https://arxiv.org/abs/1305.4577v2) gives an upper
bound on the energy in its own variational class. To evaluate the bound
with `geminal_energy_bounds`, take the two real orbital matrices and
the pair angles as decimal input. Replace each orbital matrix $Q$ by its
orthogonal polar factor. The estimate
$\|Q-W\|_F\le\|Q^TQ-I\|_F$ used above gives an interval for each entry.
Evaluate the same one-body and double occupancy expressions as
`CollinearGeminals.expect_hubbard` on these intervals. The result
bounds the energy of an exactly normalized state with equal spin
populations. All angles zero gives a Slater determinant.

The correlated two-site problem at $u=4$ and unit hopping has ground
energy $2-\sqrt8$. Bonding and antibonding orbitals with angle $\pi/8$
give this energy. Here we retain the uncertainty from the rounded frame.

```python
from decimal import Decimal
import numpy as np
from gaussianx.models.hubbard_equilibrium import geminal_energy_bounds
from gaussianx.vqs import CollinearGeminals

Q = 0.70710678 * np.array([[1., 1.], [1., -1.]])
state = CollinearGeminals(np.stack([Q, Q]), np.array([np.pi / 8]), (True,))
e = geminal_energy_bounds([[0, -1], [-1, 0]], "4", state)
assert e.lower <= 2 - Decimal(8).sqrt() <= e.upper
```

There is a useful test of whether an energy $E_n$ at number $n$ can be
a minimum for *any* external potential $\mu N$. If there are trial
upper bounds $B_j,B_k$ with $j<n<k$, then

$$
 \min(B_j+\mu j,B_k+\mu k)
 \le \frac{(k-n)B_j+(n-j)B_k}{k-j}+\mu n .
$$

Thus an energy above this chord cannot be a grand canonical minimum
in a class containing the two trials. The argument compares the two
trials separately. It requires no closure of the class under mixtures,
and makes no inference about the minimum at fixed $n$.
