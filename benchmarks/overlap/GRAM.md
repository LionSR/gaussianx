# Overlaps of the states at two times

An electron with the momentum $k$ is added to the vacuum of the phonons, and the Gaussian state $\vert \psi(t) \rangle$ follows the real-time equations of [arXiv:1707.05902v1](https://arxiv.org/abs/1707.05902v1) ([overview](../polaron/README.md)). Two matrices can be formed from this state at the times $t_i = 0, 0.2, \dots, 100$.

- $L_{ij} = C(t_j - t_i)$ with the overlap $C(t) = \langle \psi(0) \vert \psi(t) \rangle$ and $C(-t) = C(t)^\ast$. The Fourier transform of $C$ is the spectrum $A(\omega)$ of the paper.
- $G_{ij} = \langle \psi(t_i) \vert \psi(t_j) \rangle$, the overlaps of all pairs of states. This matrix is positive for every trajectory.

If one Hamiltonian acted exactly, both matrices would be equal, and the spectrum would be positive. The equations of motion of a Gaussian state project the Hamiltonian at every time on the tangent space of the current state, so $L$ and $G$ may differ, and $L$ may have negative eigenvalues. The table shows how large this error of the ansatz is. The eigenvalues are divided by the number of times (501), so that their sum is 1. The last two columns belong to the spectrum of $L$ with the window $1 - t/100$, for which every exact line gives a positive curve with the area 1 in all.

| Model | $g$ | $k$ | Largest $\vert G_{ij} - L_{ij} \vert$ | Lowest eigenvalue of $L$ | Sum of the negative ones | Lowest $A(\omega)$ | Negative area |
|---|---:|---:|---:|---:|---:|---:|---:|
| Holstein | 0.5 | 0 | 0.034 | $-0.002$ | $-0.004$ | $-0.02$ | 0.0002 |
| Holstein | 1 | 0 | 0.13 | $-0.009$ | $-0.022$ | $-0.12$ | 0.006 |
| Holstein | 1 | $\pi/2$ | 0.54 | $-0.034$ | $-0.13$ | $-0.54$ | 0.10 |
| SSH | 0.5 | 0 | 0.13 | $-0.010$ | $-0.038$ | $-0.14$ | 0.02 |
| SSH | 1 | 0 | 0.98 | $-0.13$ | $-0.43$ | $-1.9$ | 0.29 |
| SSH | 1 | 0.88 | 1.06 | $-0.20$ | $-0.78$ | $-3.1$ | 0.60 |

**Meaning for Fig. 5.** For the two curves with $g = 0.5$ and for the Holstein model with $g = 1$ the state moves nearly like an exact one, and $L$ and $G$ give maxima at the same frequencies within 0.003. For the SSH model with $g = 1$ and $k = 0.88$ the overlap of two later states has little to do with $C$. The maxima from $L$, which are those of the paper, and from $G$ differ by up to 0.11 ([`lines.csv`](../polaron/data/lines.csv)), and the negative area is 0.60. The published figure ends at $A = 0$ and does not show the negative parts.

The errors of the integration are much smaller: twice the time step of 0.005 changes $C(t)$ by at most $9 \times 10^{-4}$ and the numbers of the table by less than 0.02%. The tests check that a quadratic Hamiltonian, for which the Gaussian states are exact, does not change the overlap of two states.

Data: [`two_times.csv`](../polaron/data/two_times.csv) and [`two_time_spectra.nc`](../polaron/data/two_time_spectra.nc), written by [`reproduce_1707_05902.py`](../polaron/reproduce_1707_05902.py). Figure: [`repro_1707_two_times.pdf`](../polaron/repro_1707_two_times.pdf). Tests: [`test_overlap.py`](../../test/variational/test_overlap.py), [`test_spectra.py`](../../test/variational/test_spectra.py).
