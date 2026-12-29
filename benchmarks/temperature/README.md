# Holstein model along lines of constant coupling: stored tables

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/shi_2020_thermal/) of Shi, Demler and Cirac, [arXiv:1912.11907](https://arxiv.org/abs/1912.11907), quotes these tables for Fig. 3(a, b). The scripts that computed them are in the [folder at commit `3ce1acac`](https://github.com/LionSR/gaussianx/tree/3ce1acaca58dab0f37104714d06ce79cd9763764/benchmarks/temperature). [`benchmarks/holstein`](../holstein/README.md) computes the figure.

The values are for $50 \times 50$ sites, phonons of the frequency $\omega_b = 10$ and the electron–phonon coupling $g$, in units of the hopping. $\nu$ is the filling per site and spin. `Delta_0` and `Delta_pi` are the average and half the difference of the gaps on the two sublattices, and $\rho_s$ is a quarter of the difference between their densities.

| Table | Content |
|---|---|
| [`cuts.csv`](cuts.csv) | Stationary states for $g = 4.3$, 4.7 and 5 at 121 temperatures from 0 to 1.2: with $\nu = 0.60$, with $\nu = 0.59$ (suffix `_59`), and with $\nu = 0.60$ and equal sublattices (suffix `_uniform`). `dmu_01` is $\mu(0.60) - \mu(0.59)$, `kappa` is $\partial \mu / \partial \nu$ and `chi` its inverse from solutions at fixed $\mu$ |
| [`merger.csv`](merger.csv) | States with both orders for $g = 4.3$ and $T = 0.5$ at decreasing $\rho_s$. They end at $\nu = 0.59945$ in the uniform superconductor |
| [`fig3_samples.csv`](fig3_samples.csv) | Points of the published Fig. 3(a, b) |

[`compare.py`](compare.py) checks the relations $\partial f / \partial \nu = 2 \mu$ and $\chi \kappa = 1$ and the exchange of the sublattices in these tables, and draws [`comparison.pdf`](comparison.pdf):

~~~sh
python benchmarks/temperature/compare.py
~~~
