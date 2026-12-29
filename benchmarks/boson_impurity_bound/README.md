# Bound states of bosons around an impurity (arXiv:1512.07238)

T. Shi, Y.-H. Wu, A. González-Tudela, and J. I. Cirac, _Bound states in boson impurity models_, Phys. Rev. X **6**, 021027 (2016), [arXiv:1512.07238](https://arxiv.org/abs/1512.07238), study bosons that hop between neighboring sites of a long chain with the amplitude $J$. An impurity with two levels sits at one of the sites. With the amplitude $\Omega$, it absorbs a boson from this site and goes from its ground state to its excited state, or goes back and emits the boson. The energy $\Delta$ of the excited state is measured from the lowest energy of a free boson. The number of excitations $N$ is conserved. It counts the bosons, and one more if the impurity is excited. For every $N$ there is a bound state, in which all bosons stay near the impurity. Its energy $E_N$ lies below $\min(\Delta, 0)$, the lowest energy without the coupling, and the difference is the binding energy.

- Fig. 2 shows the binding energy against $\Omega$ for $N = 3$ and 4 and for $\Delta / J = -0.2$, 0 and 0.2.
- Fig. 3 shows the size of the bound state for $\Delta = 0$ and $N = 2$ to 5: the root mean square distances $\xi_{\mathrm g}$ and $\xi_{\mathrm e}$, in sites, of the bosons from the impurity in its ground state and in its excited state.
- Fig. 4(a) shows the two largest eigenvalues $p_+$ and $p_-$ of the matrix $\langle b_i^\dagger b_j \rangle$ for $\Delta = 0$ and $\Omega = 0.5 J$, where $b_j$ annihilates a boson on site $j$ or the excitation of the impurity. All other eigenvalues together are $N - p_+ - p_-$.

The lines belong to an ansatz in which the bosons occupy only two modes, on an infinite chain. The symbols are exact. The paper computed them with the density-matrix renormalization group (DMRG) on a chain of 1000 sites. Ours belong to the infinite chain.

~~~sh
python benchmarks/boson_impurity_bound/reproduce_1512_07238.py --workers 3      # the exact states, 74 seconds
python benchmarks/boson_impurity_bound/reproduce_1512_07238.py --stage collect  # the tables and the figures, 20 seconds
python benchmarks/boson_impurity_bound/reproduce_1512_07238.py --stage plot     # only the figures
~~~

[`digitize_1512_07238.py`](digitize_1512_07238.py) reads the published lines and symbols from the figure files in the arXiv source. Our figures have the layout of the published ones: [2](repro_1512_fig2.pdf), [3](repro_1512_fig3.pdf) and [4(a)](repro_1512_fig4.pdf). Fig. 1 and Fig. 4(b) of the paper are sketches.

## Exact states on the infinite chain

The bosons of a bound state occupy only the modes $(e - h)^{-1} \eta$ with energies $e \le E_N - E_{N-1}$, where $h$ is the matrix of the hopping and $\eta$ is the mode on the site of the impurity. The docstring of `effective_levels` in [`boson_impurity_bound.py`](../../src/gaussianx/models/boson_impurity_bound.py) gives the short proof. We use energies $e$ whose magnitudes grow by at most a factor of two from one to the next and end at $8 J$, twice the bandwidth. The 8 to 24 modes with these energies replace the chain, and the exact state is an eigenvector of a matrix with at most 20,150 rows. We compute it up to a residual of $10^{-10} J$. The columns `coarse_*` of [`exact.csv`](data/exact.csv) repeat the calculation with a factor of three. This changes the binding energies by at most $2.2 \cdot 10^{-7}$ and $\xi_{\mathrm g}$ by at most $7 \cdot 10^{-4}$ of their values, and the error with the factor of two is smaller still.

## Differences from the published values

The table gives the relative differences of the published values from ours ([`agreement.csv`](data/agreement.csv)). The figure files round the positions of the circles, in steps of 5% in Figs. 2 and 4 and of 1.5% in Fig. 3. All circles lie within half of a step from the values that the table compares them with.

| Figure | Published | Ours | Points | Median | Largest |
|---|---|---|---:|---:|---:|
| 2 | lines | ansatz | 4,575 | 0.007% | 0.04% |
| | squares and triangles, $\Delta \ge 0$ | exact, infinite chain | 87 | 0.006% | 0.04% |
| | circles, $\Delta < 0$ | exact, 1000 sites | 70 | 1.3% | 2.4% |
| 3 | lines | ansatz | 5,027 | 0.005% | 0.015% |
| | squares, triangles and pentagons, $N \ne 3$ | exact, infinite chain | 100 | 0.004% | 0.03% |
| | circles, $N = 3$ | exact, infinite chain | 34 | 0.4% | 0.7% |
| 4(a) | $p_+$ and $N - p_+ - p_-$ | exact, infinite chain | 8 | 0.005% | 0.007% |
| | $p_-$, circles | exact, infinite chain | 4 | 1.8% | 2.2% |

The table leaves out the three symbols for $N = 4$, $\Delta = 0$ and $\Omega = 0.15 J$. They deviate, as the next section describes.

## Findings

- **At one coupling, the published state is not the ground state.** For $N = 4$, $\Delta = 0$ and $\Omega = 0.15 J$, the published binding energy is 0.0670 $J$, 2.1% smaller than the exact 0.0684 $J$. The published $\xi_{\mathrm g}$ and $\xi_{\mathrm e}$ are 4.9% and 1.3% too large. Even the ansatz binds more strongly than the published state: its binding energy is only 0.1% smaller than the exact one. So the DMRG calculation had not reached the ground state.
- **At weak coupling, the bound state is wider than the chain of 1000 sites.** For $\Delta = -0.2 J$ and $\Omega = 0.02 J$, the infinite chain has $\xi_{\mathrm g} = 579$ sites for $N = 3$ and 614 sites for $N = 4$. On an open chain of 1000 sites with the impurity in the middle, the exact binding energies are 2.9% and 4.4% smaller than on the infinite chain (columns `open_*` of [`exact.csv`](data/exact.csv)). The circles of Fig. 2 for $N = 4$ follow this: at $\Omega = 0.02 J$ the published value lies 5.5% below that of the infinite chain and 1.1% below that of 1000 sites. For $N = 3$ the two chains differ by less than one step of the rounding, too little to tell them apart.
- **A factor of two is missing in Table I.** For $\Delta < 0$ and weak coupling, Table I of the paper gives $E_N = \Delta - \Omega^2 / \sqrt{4 \vert \Delta \vert (\vert \Delta \vert + 4 J)}$. The shift of the energy in second order of $\Omega$ is twice as large. For $\Delta = -0.2 J$ and $\Omega = 0.02 J$ it is $4.36 \cdot 10^{-4} J$, close to the published line of Fig. 2 at $4.38 \cdot 10^{-4} J$, where the formula of Table I gives $2.18 \cdot 10^{-4} J$.
- **A sign is missing in Fig. 3.** The lengths are proportional to $\Omega^{-2/3}$. The label in the figure reads $\Omega^{2/3}$.
- **Accuracy of the ansatz.** Its binding energy is at most 0.18% too small at the 192 couplings of the symbols. For $\Delta = 0$, its $\xi_{\mathrm g}$ is 2.1% too small for $N = 2$ and 1.0% for $N = 5$, and its $\xi_{\mathrm e}$ is 0.5 to 0.6% too small. In the exact states with $\Delta = 0$ and $\Omega = 0.5 J$, the two largest eigenvalues $p_+$ and $p_-$ leave out fewer than 0.002 excitations.

## Results that are not yet on the benchmark page

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/waveguide_qed/shi_2016_boson_impurity/) describes an earlier calculation on finite chains, with 140 of the 192 published couplings. Its pictures and [`summary.json`](data/summary.json) belong to that calculation. It leaves open whether a factor of two is missing in Table I, and it compares with the published symbols by eye.
