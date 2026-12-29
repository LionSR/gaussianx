# Gaussian purifications (arXiv:2009.11884)

B. Windt, A. Jahn, J. Eisert, and L. Hackl, _Local optimization on pure Gaussian state manifolds_, SciPost Phys. **10**, 066 (2021), [arXiv:2009.11884](https://arxiv.org/abs/2009.11884), minimize functions of pure Gaussian states by gradient descent. One of their examples is the entanglement of purification. A purification of a mixed state of two regions $A$ and $B$ is a pure state of $A$, $B$ and two auxiliary systems $A'$ and $B'$ whose restriction to $A$ and $B$ is the given state. The entanglement of purification is the smallest entropy of $AA'$ among all purifications. We give entropies in nats.

The states belong to two regions of a ring with 100 sites, with $d$ sites between them. The ring is either a Klein–Gordon field with the mass $m/\delta = 0.1$, where $\delta$ is the lattice spacing, or the critical transverse-field Ising chain. The regions have $N_A$ and $N_B$ sites, and the auxiliary systems $N_{A'}$ and $N_{B'}$ modes. The paper tests two conjectures:

- A Gaussian state has a Gaussian purification with the smallest entropy. Table V compares the minimum over all purifications with the one over Gaussian purifications, for the Ising chain and one site or mode in each part.
- The smallest entropy needs only $N_{A'} = N_A$ and $N_{B'} = N_B$ modes. Table VI lists the minima over Gaussian purifications for both models and nine choices of the four numbers.

A Mathematica notebook in the arXiv source contains four more examples, with one site in $A$ and three in $B$. Two of them minimize the complexity of a purification, Eq. (180) of the paper, which measures how far the purification is from the vacuum of all modes.

~~~sh
python benchmarks/gaussian_purification/reproduce_2009_11884.py  # one minute on a desktop
~~~

[`digitize_2009_11884.py`](digitize_2009_11884.py) reads the published tables from the arXiv source, and from the notebook the four curves that show how its minimizations converge. The files are in [`data`](data):

- [`published.csv`](data/published.csv) has the published values and [`minima.csv`](data/minima.csv) ours. The column `x` is the distance $d$ and `y` the entropy. In the names of the curves, `1+2 with 2+1` stands for $N_A + N_B$ with $N_{A'} + N_{B'}$. For the notebook, `x` numbers the successive values of a minimization, beginning with the start.
- [`agreement.csv`](data/agreement.csv) lists the smallest and the largest value of the published minus our entropy for every column of the tables.
- [`notebook.csv`](data/notebook.csv) compares the four examples of the notebook.

## Method

All Gaussian purifications with the same auxiliary modes follow from one of them by a symplectic transformation (bosons) or a rotation (fermions) of these modes. [`purification.py`](../../src/gaussianx/observable/purification.py) starts from the canonical purification, in which the auxiliary modes are a mirrored copy of $A$ and $B$, and from seven random transformations of it, and minimizes the entropy with L-BFGS. For one site in each region, `exact_eop_fermion` minimizes over all unitary transformations of the auxiliary modes that conserve the fermion parity, in Fock space.

The column `spread` of [`minima.csv`](data/minima.csv) is the difference between the highest and the lowest entropy that the eight starts reach. It is zero to twelve decimal places in all cases.

## Differences from the published values

| Values | Number | Published minus our entropy |
|---|---:|---:|
| Table V, Gaussian purifications | 5 | $-1 \cdot 10^{-9}$ to $5 \cdot 10^{-9}$ |
| Table V, all purifications | 5 | $1.5 \cdot 10^{-7}$ to $2.8 \cdot 10^{-7}$ |
| Table VI, Klein–Gordon field | 45 | $-1.2 \cdot 10^{-8}$ to $4.8 \cdot 10^{-8}$ |
| Table VI, Ising chain | 45 | $0$ to $8.7 \cdot 10^{-7}$ |

The tables of the paper have eight decimal places. All differences with a size above $1.2 \cdot 10^{-8}$ are positive, as for minimizations that stop a little above the minimum. The four examples of the notebook show this directly. They stop when two successive values differ by less than $10^{-8}$, but the values approach their limits like geometric series, so the remaining distance can be much larger than the last step:

| Example | Parameters | Iterations | Ratio of successive steps | Last value minus our minimum | Limit minus our minimum |
|---|---|---:|---:|---:|---:|
| Klein–Gordon field, entanglement | $d = 5$ | 44 | 0.638 | $1.2 \cdot 10^{-8}$ | $6 \cdot 10^{-11}$ |
| Klein–Gordon field, complexity | $d = 5$ | 6 | 0.014 | $6 \cdot 10^{-12}$ | $< 10^{-12}$ |
| Ising chain, entanglement | $J = 1.7$, $h = 1$, $d = 1$ | 104 | 0.666 | $1.8 \cdot 10^{-8}$ | $9 \cdot 10^{-12}$ |
| Ising chain, complexity | $J = 2.5$, $h = 2$, $d = 5$ | 863 | 0.992 | $1.2 \cdot 10^{-6}$ | $2 \cdot 10^{-9}$ |

Here $J$ is the coupling of the Ising chain and $h$ the transverse field; the tables of the paper have $J = h$. The limit is the extrapolation of the last three values to infinitely many iterations.

With one mode in $A'$ and one in $B'$, our minimum over all purifications equals the one over Gaussian purifications to twelve decimal places, for the state of Table V and for the critical chain. Two modes in each auxiliary system instead of one do not lower the entropy of two sites in either model. Both results support the conjectures of the paper.

## Settings of the published values

- **Table V does not belong to the ground state of the critical chain.** The notebook also defines the lowest state with an odd number of fermions. The phase factor in this definition belongs to an even number. It multiplies the correlations between sites at the distance $r$ by $\cos(\pi r / 100)$, and the state of the ring is no longer pure. With this state we obtain the Gaussian column of Table V, so we infer that the table was computed with it. The ground state gives the first column for the Ising chain in Table VI.
- **The complexity of fermions in the notebook is smaller than Eq. (180) by the factor $1/\sqrt{2}$**, because the program takes the real part of $\sqrt{i \thinspace \mathrm{tr} \ln^2 \Delta / 8}$, the expression in Table IV, where $\Delta$ is the rotation between the covariance matrices of the purification and of the vacuum. The table above compares it with our minimum divided by $\sqrt{2}$.

## Results that are not yet on the benchmark page

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/bosonic_geometry/windt_2021_gaussian_opt/) lists the same differences without the explanation by the rule at which the program stops, and says that the notebook has no numbers of iterations.

The page also compares the minima with an upper bound, the entropy of the purification in Eq. (191) of the paper with $T_{A'B'} = T_{AB}$. The matrix $T_{AB}$, which brings the state to its normal form, is not unique, and for the Ising chain this entropy depends on its choice. The entropy of the canonical purification, known as the reflected entropy, does not. For the Klein–Gordon field both are equal, and for the Ising chain the earlier calculation gave a bound of 2.1 to 2.3 times the reflected entropy. The reflected entropy lies 7 to 10% above the minimum for the field and 28 to 44% for the chain. [`minima.csv`](data/minima.csv) lists it together with a lower bound, half the mutual information of $A$ and $B$.

The figures of the page ([Table V](repro_2009_table5_conjecture1.pdf), [Table VI](repro_2009_table6_conjecture2.pdf), [complexity and convergence](repro_2009_cop_and_convergence.pdf)) belong to an earlier calculation, which gave the same minima. The script above no longer draws them. It also leaves out the complexity at other distances and the comparison of two minimization methods.
