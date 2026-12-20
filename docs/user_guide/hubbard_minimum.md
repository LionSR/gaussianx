# The Gaussian minimum of the attractive Hubbard model

A stationary solution of the gap and number equations gives a trial energy.
How much could the energy decrease if the state were allowed to break
translation invariance, or to mix the two spin components?

Consider a finite periodic lattice of $V$ sites with

$$
H=\sum_{k,\sigma}\epsilon_k c_{k\sigma}^\dagger c_{k\sigma}
       -g\sum_x n_{x\downarrow}n_{x\uparrow},\qquad
\epsilon_k=\epsilon_{-k},\quad g>0.
$$

Fix the **mean** particle number $\langle N\rangle=2m$ and put $\rho=m/V$.
A Gaussian state here is an even quasifree state, pure or mixed. A projection
onto a single particle number sector can take a state outside this class.

**Proposition.** Write $f(t)=\sqrt{t(1-t)}$. The least Gaussian energy equals

$$
\min_{\substack{0\le p_k\le1\\ \sum_k p_k=m}}
\left\{ 2\sum_k\epsilon_k p_k-\frac{gm^2}{V}
                 -\frac{g}{V}\left(\sum_k f(p_k)\right)^2\right\}.
\tag{1}
$$

The minimum is the same if one requires both spin populations to have
mean $m$. No uniqueness assertion is needed. The formula applies also to
a shell on which the gap vanishes.

For related results in generalized Hartree–Fock theory see
[Bach, Lieb and Solovej, §III.g](https://arxiv.org/abs/cond-mat/9312044).
We give the argument at fixed mean number since the inequalities in the
proof also give computable error bounds.

For a nonuniform external potential at fixed chemical potential, see
[the Hubbard model in a trap](hubbard_trap.md).

## Reduction to occupation numbers

Let $\rho_x$ be half the trace of the local spin density matrix and
$\mathbf s_x$ its spin expectation, with the Pauli matrices divided by two.
Put $F_x=\langle c_{x\downarrow}c_{x\uparrow}\rangle$ and let $D$ denote
the double occupancy averaged over sites. Wick's rule gives

$$
VD=\sum_x(\rho_x^2-|\mathbf s_x|^2+|F_x|^2)
  \le V\rho^2+\sum_x\big((\rho_x-\rho)^2+|F_x|^2\big).
\tag{2}
$$

Label the plane waves by
$c_{x\sigma}=V^{-1/2}\sum_k e^{-ikx}c_{k\sigma}$. Thus the density
matrix of a translation-invariant state is the inverse transform
$V^{-1}\sum_k e^{ik(x-y)}n_{k\sigma}$ at sites $x,y$. For
$\alpha=(k,\sigma)$ define a vector indexed by $q$ with two entries at each
momentum,

$$
v_\alpha(q)=
\left(
\mathbf 1_{q\ne0}\langle c_{k\sigma}^\dagger c_{k+q,\sigma}\rangle,
\ s_\sigma\langle c_{k\sigma}c_{q-k,\bar\sigma}\rangle
\right),\qquad s_\downarrow=1,\quad s_\uparrow=-1.
$$

The sign in the second entry compensates for interchanging the
annihilation operators. The first entry omits precisely the uniform
density. Thus Parseval's identity gives

$$
\sum_x\big((\rho_x-\rho)^2+|F_x|^2\big)
        =\frac{1}{4V}\left\|\sum_\alpha v_\alpha\right\|^2.
$$

The generalized one-body density matrix $R$ satisfies $0\le R\le I$,
hence $R^2\le R$. In the row with diagonal entry
$n_\alpha=\langle c_\alpha^\dagger c_\alpha\rangle$ this bounds the sum
of the squared moduli of all off-diagonal entries by
$n_\alpha-n_\alpha^2$. The entries of $v_\alpha$ are among these entries,
up to signs and complex conjugation. In particular
$\|v_\alpha\|\le f(n_\alpha)$.

Pair $(k,\uparrow)$ with $(-k,\downarrow)$ and denote the average of their
occupations by $p_k$. By the triangle inequality and concavity of $f$,

$$
\left\|\sum_\alpha v_\alpha\right\|\le
  \sum_\alpha f(n_\alpha)\le 2\sum_k f(p_k).
$$

The kinetic energy is $2\sum_k\epsilon_k p_k$. Substitution in (2) proves
the lower bound in (1). Conversely for any admissible $p$ take

$$
\prod_k\left(\sqrt{1-p_k}+\sqrt{p_k}\,
              c_{k\uparrow}^\dagger c_{-k\downarrow}^\dagger\right)|0\rangle .
$$

This Gaussian state has uniform density, vanishing local spin and
$F_x=V^{-1}\sum_k f(p_k)$. Its energy is the expression in braces in (1),
which proves the proposition.

## Bounds from a trial chemical potential and gap

Take arbitrary positive $w_k$, put $a_k=g\sum_j w_j/(Vw_k)$ and choose a
real number $\nu$. By Cauchy–Schwarz,

$$
\frac{g}{V}\left(\sum_k f(p_k)\right)^2\le
\sum_k a_kp_k(1-p_k).
$$

For $\xi_k=\epsilon_k-\nu$ let $x_k$ be the nearest point in $[0,1]$ to
$1/2-\xi_k/a_k$. Completing the square gives, for every admissible state,

$$
\langle H\rangle\ge B+\sum_k a_k(p_k-x_k)^2,\qquad
B=-gm^2/V+2\nu m+\sum_k\left(2\xi_k x_k-a_k x_k(1-x_k)\right).
\tag{3}
$$

There is no need to have $\sum_k x_k=m$. To obtain an upper bound $A$,
evaluate (1) at any admissible $q$. For integer $m$, as in the computation
below, one can choose dyadic numbers $q_k$ near $x_k$ in $[0,1]$ with sum
exactly $m$. If $p$ belongs to a minimizer, (3) implies

$$
\left|2\sum_k\epsilon_k p_k-K_0\right|
\le R_0,\qquad
K_0=2\nu m+2\sum_k\xi_k x_k,\qquad
R_0=\sqrt{(A-B)\sum_k 4\xi_k^2/a_k}.
$$

Since $\langle H\rangle=K-gVD$, every minimizer satisfies

$$
\frac{K_0-R_0-A}{gV}\le D\le\frac{K_0+R_0-B}{gV}.
$$

For an auxiliary potential $+\mu N$ and a trial gap $\Delta$, take
$\nu=g\rho-\mu$ and $w_k=(\xi_k^2+\Delta^2)^{-1/2}$ wherever finite.
For a paired solution of the number and gap equations, $a_k$ then equals
$2\sqrt{\xi_k^2+\Delta^2}$ and equality holds in (3) at that solution.
The bounds remain valid for approximate solutions. If a denominator
vanishes, one may take any positive weight there.

## The free determinant and the limit of weak attraction

Suppose the highest occupied shell has $s$ orbitals and contains
$r$ particles per spin, with $0<r<s$ an integer. At $g=0$ a determinant
filling any $r$ plane waves in the shell gives $D=\rho^2$ for the
double occupancy per site. For $g>0$ the term with $f$ in (1) favours
equal occupations within each degenerate shell, by strict concavity of
$f$. As $g\downarrow0$, only the highest occupied shell contributes to
the anomalous density. Its contribution tends to $s f(r/s)/V$. Thus

$$
 \lim_{g\downarrow0}D=\rho^2+\frac{r(s-r)}{V^2}.
$$

For instance on the $10\times10$ square at $\rho=0.1$, nine levels lie
strictly below a shell of multiplicity four. The free determinant gives
$0.0100$ and the paired states approach $0.0103$.

`hubbard_equilibrium.filling_modes` supplies the momentum occupations
and pair amplitudes to both `fixed_filling` and the real-space construction
in `hubbard_fgs.solve_balanced_hubbard_fgs`. Write
$E_k=\sqrt{(\epsilon_k-\nu)^2+\Delta^2}$. For $g>0$, a positive gap
requires $(g/2V)\sum_k 1/E_k=1$. At zero gap one checks that the left
side is at most one and that the number of levels below $\nu$ gives
the prescribed filling. The reported residual includes both tests.

Near a partially occupied shell of energy $\epsilon_0$, the displacement
$\nu-\epsilon_0$ can be much smaller than $\epsilon_0$. Subtract
$\epsilon_0$ from every energy before solving for the displacement.
For example, on a flat band the equations have the exact solution

$$
 \nu-\epsilon_0=g(\rho-1/2),\qquad \Delta=g\sqrt{\rho(1-\rho)}.
$$

Replacing all small positive $E_k$ by a numerical cutoff would destroy
this limit. At zero temperature the factor $1/E_k$ is used for every
$E_k>0$. At positive temperature the value of
$\tanh(\beta E_k/2)/E_k$ at zero is $\beta/2$.

To recover the state in real space, take the inverse discrete Fourier
transforms of the occupations and anomalous amplitudes. Each matrix
element depends only on the displacement of its two sites. The paired
momentum blocks have trace one and determinant zero. At $g=0$ the
unpaired determinant is also a projector, even if its occupied set is
not invariant under inversion. Its density matrix can be complex.
The unitary change of basis preserves purity. Thus constructing the full
covariance takes $O(V^2)$ operations and requires no eigendecomposition.

For comparison, the exact two-body equation on a finite lattice has
a pole at the band minimum. Let $\epsilon_*$ denote this minimum and
write the energy of the pair as $2\epsilon_*-gx$. Then

$$
 \frac1V\sum_k\frac{g}{2(\epsilon_k-\epsilon_*)+gx}=1 .
$$

Retaining just one lowest orbital gives $x\ge 1/V$, and replacing all
orbital energies by the minimum gives $x\le1$. Solving for $x$ keeps a
fixed interval even when the binding energy is much smaller than $t$.
For the rings and squares in the paper the band minimum is $-2Dt$
in spatial dimension $D$. A two-site ring with a single bond has
$\epsilon_*=-t$ instead. The functions that compare with the paper
use its shift $-E-4Dt$ on every size.

## A pair on forty sites

Install the `certify` extra for interval arithmetic with
[Arb](https://python-flint.readthedocs.io/en/latest/arb.html). The arguments
are decimal strings. The dispersion is $-2\sum_i\cos k_i$, with hopping one.

```python
from gaussianx.models.hubbard_equilibrium import attractive_gaussian_bounds

b = attractive_gaussian_bounds(
    (40,), 1, "4", potential="2.802750451284132", gap="0.5223876009802533"
)
print(b.energy_lower, b.energy_upper)
```

The minimum total energy lies between $-5.63140543566066$ and $-5.63140543566065$.
Shifting the one-particle band minimum to zero gives the binding energy
$-E-4$. Consequently any Gaussian state with this mean number has binding
energy at most $1.63140543566066$. The blue path in
[Shi et al., Fig. 1(a)](https://arxiv.org/pdf/2308.06700v1#page=4)
gives $1.635115$ with a coordinate uncertainty of about $0.000223$.
Changing the initial state or allowing more general Gaussian covariances
cannot close this gap at the stated parameters. The conclusion depends on
the mean number and the energy convention. It gives no bound on a
general interacting two-particle wavefunction.

How sensitive is this conclusion to the number constraint? Keep $\nu$
and the weights in (3) fixed but put $m=1+\delta$. The lower bound
changes by $-2\mu\delta-g\delta^2/40$. With the same shift of two per
particle, this gives

$$
-E-4m\le 1.63140543566066
          +2(2.802750451284132-2)\delta+0.1\delta^2.
$$

The right side increases for $\delta\ge -1$. Reaching even the lower
edge of the interval $1.63511485\pm0.00022318$ by changing only the
mean number would require $\langle N\rangle>2.00434$. The calculation
gives a necessary condition for this explanation. The actual filling
used in the numerical calculation is unknown beyond the stated target.
