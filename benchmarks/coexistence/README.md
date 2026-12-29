# Phase separation in the Holstein model: stored tables

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/shi_2020_thermal/) of Shi, Demler and Cirac, [arXiv:1912.11907](https://arxiv.org/abs/1912.11907), quotes these tables. The scripts that computed them are in the [folder at commit `3ce1acac`](https://github.com/LionSR/gaussianx/tree/3ce1acaca58dab0f37104714d06ce79cd9763764/benchmarks/coexistence). [`benchmarks/holstein`](../holstein/README.md) computes the figures of the paper.

The values are for $50 \times 50$ sites, phonons of the frequency $\omega_b = 10$ and the electron–phonon coupling $g$, in units of the hopping. $\nu$ is the filling per site and spin, $f$ the free energy per site, and $f_s = f + 4 g^2 \nu / \omega_b$. A charge-density wave (CDW) and a uniform superconductor (SC) coexist at the chemical potential $\mu$ at which their grand potentials $f - 2 \mu \nu$ are equal. For fillings between those of the two phases, their mixture has a lower free energy than the homogeneous states.

| Table | Content |
|---|---|
| [`stationary.csv`](stationary.csv) | The two phases, and a stationary state with both orders, at and next to the coexistence points for $g = 5$ and $T = 0.2$ |
| [`profile.csv`](profile.csv) | 34 homogeneous states with both orders for $g = 5$ and $T = 0.2$ |
| [`cuts.csv`](cuts.csv) | Coexistence points for $g = 4.3$, 4.7 and 5 at $T = 0.2$ and 0.5, and the free energies at $\nu = 0.60$ of the mixture (`f_mix`), of the state with both orders (`f_branch`) and of the uniform one (`f_uniform`) |
| [`boundaries/criteria.csv`](boundaries/criteria.csv) | For $\nu = 0.60$ and 68 temperatures, the couplings at which $\mu(0.60) = \mu(0.59)$ (`g_increment`), at which the uniform state becomes unstable to charge order (`g_checkerboard`) and at which coexistence begins (`g_tangent`) |
| [`boundaries/sizes.csv`](boundaries/sizes.csv) | The same couplings on lattices from $20 \times 20$ to $80 \times 80$ at three temperatures |
| [`boundaries/transitions.csv`](boundaries/transitions.csv) | For 33 couplings, the temperature at which pairing ends (`T_pairing`) and the interval in which the uniform state is unstable to charge order (`T_soft_lower`, `T_soft_upper`) |
| [`stationary_filling.csv`](stationary_filling.csv) | Homogeneous states at 101 fillings for $g = 5$ and $T = 0.2$ |
| [`fig3_samples.csv`](fig3_samples.csv), [`published_filling.csv`](published_filling.csv) | Points of the published Fig. 3(c, d), the second table with those of the inset of Fig. 1(a) |
| [`boundaries/fig1_blue.csv`](boundaries/fig1_blue.csv), [`fig1_red.csv`](boundaries/fig1_red.csv) | Points of the two lines in the published Fig. 1(a): blue where phase separation begins, red where pairing begins |
| [`filling_comparison.csv`](filling_comparison.csv) with a [figure](filling_curve.pdf), [`boundaries/blue.csv`](boundaries/blue.csv), [`red.csv`](boundaries/red.csv) | Differences between the computed and the published values |

At $g = 5$ and $T = 0.2$ a CDW with $\nu = 0.500005$ and an SC with $\nu = 0.686336$ coexist at $\mu = -4.70102$. By particle–hole symmetry, an SC with $\nu = 0.313664$ and a CDW with $\nu = 0.499995$ coexist at $\mu = -5.29898$. For $\nu = 0.60$ and $T = 0$, coexistence begins at $g = 3.81$, while the line of phase separation in the published Fig. 1(a) begins at 4.34.
