# Impurity ground states as superpositions of Gaussian states (arXiv:1609.00735)

S. Bravyi and D. Gosset, _Complexity of quantum impurity problems_, Commun. Math. Phys. **356**, 451–500 (2017), [arXiv:1609.00735](https://arxiv.org/abs/1609.00735), study a few interacting fermionic modes, the impurity, that are coupled to many free modes. They prove that a superposition of $\exp[O(b^3)]$ Gaussian states reaches the ground energy within $2^{-b}$, for any number of free modes. Their numerical example shows that two states already come very close. It is a ring of $2n$ Majorana modes $c_j$ with the Hamiltonian

$$
H = i \sum_{j=1}^{2n} c_j c_{j+1} + U a_1^\dagger a_1 a_2^\dagger a_2 , \qquad c_{2n+1} = c_1 .
$$

The impurity consists of the two fermionic modes $a_j = (c_{2j-1} + i c_{2j})/2$ with $j = 1$ and 2, which repel each other with the strength $U$.

- Fig. 1 shows the accuracy of an approximation that the proof uses. Zolotarev's approximation replaces $\sqrt{x}$ on the interval $\omega \le x \le 1$ by $x P_d(x) / Q_d(x)$ with two polynomials of degree $d$. The figure shows the largest relative error $r(\omega, d)$ for five degrees.
- Fig. 2 shows the difference between an upper and a lower bound on the ground energy $e_g$ for $n = 8$ to 40 and $U = 1$, 8 and 64. The upper bound is the lowest energy that the paper finds for one Gaussian state ($\chi = 1$) or for a superposition of two ($\chi = 2$). The lower bound comes from a semidefinite program.
- Eq. (175) lists the ground energy with eight digits for five values of $n$.

We compute the ground energy itself instead of the lower bound. Our Fig. 2 therefore shows $E_\chi - e_g$, where $E_\chi$ is the lowest energy that we find for a superposition of $\chi$ Gaussian states.

~~~sh
python benchmarks/bravyi_gosset/reproduce_1609_00735.py --workers 3      # the energies for all n and U, 17 minutes
python benchmarks/bravyi_gosset/reproduce_1609_00735.py --stage collect  # the tables and the figures, 5 seconds
python benchmarks/bravyi_gosset/reproduce_1609_00735.py --stage plot     # only the figures
~~~

The times are for a desktop. The ground energies need the extra `tn`. [`digitize_1609_00735.py`](digitize_1609_00735.py) reads the published values from the arXiv source. Our figures have the layout of the published ones: [1](fig1_zolotarev.pdf) and [2](fig2_variational.pdf). The folder [`data`](data) holds the tables with our values and the published ones.

## Method

- **Ground energy.** The density matrix renormalization group (DMRG) gives the ground energy with bond dimension 144. With bond dimension 96 the energy is at most $4 \cdot 10^{-11}$ higher. An independent calculation with NumPy and QuSpin, [`check_compressed_bath.py`](check_compressed_bath.py), starts from a mean-field state and diagonalizes the Hamiltonian in up to 16 modes, those of the impurity and the ones that couple to it most directly. All other quasiparticle modes of the mean-field state stay empty. This gives upper bounds, which agree with the DMRG energies within $5 \cdot 10^{-10}$ for $U = 1$ and within $1.4 \cdot 10^{-6}$ for all $U$.
- **Gaussian states.** `minimizers.minimize` minimizes the energy of one state, starting from the empty state, and `minimizers.minimize_gaussian_sum` that of a superposition of two. The second state starts as a random rotation of the first, and we keep the lowest result of three starts. For $U = 8$ and 64 the three energies agree within $2 \cdot 10^{-12}$. For $U = 1$ many pairs of states have nearly the same energy, and the minimization is less accurate. The three energies then differ by up to $2.2 \cdot 10^{-10}$, and by more for $n = 24$, 36 and 40, where one or two starts do not converge within 20,000 steps. Our distances for $U = 1$ and $\chi = 2$ may thus be too large by about $10^{-10}$. For $n = 8$, the tolerance $10^{-11}$ and 60,000 steps, which the script does not use, give $1.7 \cdot 10^{-11}$ instead of $5.0 \cdot 10^{-11}$.

[`runs.csv`](data/runs.csv) lists these differences for every $n$ and $U$: `coarse` between the two bond dimensions and `spread` between the highest and the lowest of the three starts. The column `converged` counts the starts that converge. The lowest one always does, and `gradient` and `steps` belong to it.

## Differences from the published values

| Values | Number | Published value divided by ours |
|---|---:|---:|
| Fig. 1, with the setting below | 2,540 | 0.94 to 1.10 |
| Fig. 2, one state | 26 | 0.97 to 1.01 |
| Fig. 2, one state, $n = 40$ and $U = 1$ | 1 | 0.09 |
| Fig. 2, two states | 27 | 25 to 2,100 |

Both figures are bitmaps. One pixel changes the value by 10% in Fig. 1 and by 4% in Fig. 2.

- **Two states.** The published differences of the bounds lie between $1.0 \cdot 10^{-7}$ and $3.4 \cdot 10^{-6}$. They include the distance of the lower bound from the ground energy, which we do not know. The lowest energy of two Gaussian states is at most $8 \cdot 10^{-8}$ above the ground energy.
- **Eq. (175).** Of the 15 energies, 11 agree with the ground energy within the rounding of their last digit. Three are higher by $0.9 \cdot 10^{-6}$ to $2.1 \cdot 10^{-6}$.
- **$n = 40$ and $U = 1$.** The listed energy, −50.848545, is $2.6 \cdot 10^{-4}$ higher than the ground energy, −50.848801. Our energy of two Gaussian states, an upper bound, already lies $2.6 \cdot 10^{-4}$ below the listed value. The published difference of the two bounds for one state is $2.6 \cdot 10^{-5}$. Our lowest energy of one Gaussian state is −50.848520. If no such state has a lower energy, the published lower bound is −50.848546 or higher. It would then lie above the ground energy, which a lower bound cannot do. We do not know the reason.

## Setting of Fig. 1

The polynomials follow from elliptic functions with the modulus $\mu = \sqrt{1 - \omega}$, Eq. (67) of the paper. The paper mentions MATLAB, whose functions expect the parameter $m = \mu^2$ and not the modulus. The published curves agree with a calculation that sets $m = \mu$. It gives the solid lines in our figure. The dashed lines show the error for $m = \mu^2$, which is what Eq. (67) means. It is 1.7 to 28 times smaller.

## Results that are not yet on the benchmark page

- The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/lcgs/bravyi_gosset_2017_impurity/) compares with upper bounds on the ground energy instead of the ground energy itself.
- The energies of two and three Gaussian states on the page belong to minimizations that had not converged. They lie $2 \cdot 10^{-8}$ to $2.7 \cdot 10^{-6}$ above the ground energy, 27 to 390 times as far as our energies of two states. The statement of the page that a third state lowers the energy by at most $1.7 \cdot 10^{-8}$ rests on them.

The page links to a [table](table_energies_1609_00735.csv) of these energies and to a [figure](fig3_bath_compression_and_rank.pdf) with further checks. Both belong to an earlier calculation, and the script no longer writes them.
