# Response of stationary Holstein states: stored tables

The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/shi_2020_thermal/) of Shi, Demler and Cirac, [arXiv:1912.11907](https://arxiv.org/abs/1912.11907), quotes these values. The scripts that computed them are in the [folder at commit `3ce1acac`](https://github.com/LionSR/gaussianx/tree/3ce1acaca58dab0f37104714d06ce79cd9763764/benchmarks/response). [`benchmarks/holstein`](../holstein/README.md) computes the figures of the paper.

The values are for $50 \times 50$ sites, phonons of the frequency $\omega_b = 10$ and the electron–phonon coupling $g$, in units of the hopping. $\nu \pm r$ are the fillings per spin on the two sublattices, and $\mu \pm b$ their chemical potentials.

| Table | Content |
|---|---|
| [`charge.csv`](charge.csv) | States at and next to $g = 4.3$, $T = 0.5$ and $\nu = 0.60$ for several $r$, and the derivatives of $\mu$ and $b$ with respect to $\nu$ and $r$ |
| [`softening.csv`](softening.csv) | The same derivatives for the uniform superconductor at $g = 4.3$ and $\nu = 0.60$ against $T$ |

The uniform superconductor is stable to charge order as long as $\partial b / \partial r > 0$. In the second table this derivative has its minimum 0.000859 at $T = 0.538$.

`implicit_jvp` in [`observable/response.py`](../../src/gaussianx/observable/response.py) computes such derivatives from one linear system. For $\partial \mu / \partial \nu$ at $g = 5$, $T = 0.2$ and $\nu = 0.60$, it agrees with finite differences of new solutions (steps $2 \times 10^{-5}$ and $10^{-5}$, extrapolated) and takes less time than two such solutions. The times are for a laptop, after compilation:

| State | Implicit | Finite differences | Time (ms) | Time of two solutions (ms) |
|---|---:|---:|---:|---:|
| Both orders | −6.93222601695 | −6.93222602090 | 85.4 | 958.8 |
| Uniform superconductor | 1.59305492879 | 1.59305492881 | 66.1 | 512.4 |
