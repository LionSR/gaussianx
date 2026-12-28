# Thermal states of the open Ising chain in two packages

The critical Ising chain with eight sites and open ends is treated twice: exactly, as free fermions, by [`gaussianx.models.ising`](../../src/gaussianx/models/ising.py), and by variational Monte Carlo with netketx (repository [FeedforwardTNS](https://github.com/LionSR/FeedforwardTNS)). Neither package imports the other one. They share only the table [`vmc.csv`](vmc.csv).

$$H = - J \sum_{i=1}^{L-1} Z_i Z_{i+1} - h \sum_{i=1}^{L} X_i ~, \qquad L = 8 ~, \quad J = h = 1 ~.$$

~~~sh
python benchmarks/ising/spin.py     # in the environment of netketx, about 15 minutes: vmc.csv
python benchmarks/ising/compare.py  # in the environment of gaussianx, 10 seconds: the other tables and the figure
~~~

The table comes from [revision `5316ac51`](https://github.com/LionSR/FeedforwardTNS/tree/5316ac51) of netketx.

Energies and entropies are per site, with $e = \mathrm{tr}(\rho H) / L$, entropies are in nats, $m_x$ is the average of $\langle X_i \rangle$ over the sites and $C_{zz}$ that of $\langle Z_i Z_{i+1} \rangle$ over the seven bonds. All averages are traces over the $2^8$ spin states, without a projection on a parity. netketx defines the coupling with the opposite sign, so `spin.py` passes $J = -1$.

## Two ensembles at the same energy

- The Gibbs state $\rho \propto e^{-\beta H}$ has the lowest free energy $e - s / \beta$, with the von Neumann entropy $s$ per site.
- The Rényi-2 state $\rho \propto \max(E_c - H, 0)$ has the lowest $e - s_2 / \beta$, with $s_2 = -\ln \mathrm{tr} \rho^2 / L$. It contains only the states below the energy $E_c$, which $\beta$ fixes. For $\beta > 5.42$ it is the ground state.

At the same $\beta$ the two states have different energies, so they are compared at the same energy. For every trained state `at_energy` finds the exact Gibbs state and the exact Rényi-2 state with the energy of that state, without interpolating a table. Because $e = -h m_x - J (L - 1) C_{zz} / L$, the difference in $C_{zz}$ is then $-8/7$ of the one in $m_x$.

At the same energy the Rényi-2 state differs from the Gibbs state by at most 0.021 in $m_x$ and 0.024 in $C_{zz}$, both for the Rényi-2 state with $\beta = 2.1$, and by at most 0.044 in $S_2 / L$, for the one with $\beta = 0.64$.

## Trained states

`spin.py` trains a matrix product state for the ground state and matrix product density operators for the thermal states, all with bond dimension 6 and with three seeds. The Gibbs states (Kraus dimension 2) come from imaginary time evolution in steps of 0.01 from the infinite temperature state, the Rényi-2 states (Kraus dimension 4) from 500 steps of minimization of $\beta e - s_2$ from a random start.

The table gives mean and standard deviation over the seeds in units of $10^{-3}$. The excess is that of $\beta e - s$ or $\beta e - s_2$ over the exact minimum, for the ground state that of $e$. The other columns are the average in the trained state minus that in the exact state with the same energy.

| State | Excess | $m_x$, Gibbs | $m_x$, Rényi-2 | $S_2 / L$, Gibbs | $S_2 / L$, Rényi-2 |
|---|---:|---:|---:|---:|---:|
| ground state | 0.08 ± 0.05 | 0.7 ± 0.3 | 0.7 ± 0.3 | −0.4 ± 0.3 | −0.4 ± 0.3 |
| Gibbs, $\beta = 0.5$ | 0.02 ± 0.00 | 0.1 ± 0.2 | 2.9 ± 0.2 | 0.8 ± 0.0 | −40.9 ± 0.0 |
| Gibbs, $\beta = 1$ | 0.04 ± 0.00 | 0.1 ± 0.1 | 9.2 ± 0.1 | 0.5 ± 0.0 | −32.4 ± 0.0 |
| Gibbs, $\beta = 2$ | 0.23 ± 0.01 | 0.0 ± 0.1 | 11.4 ± 0.1 | −0.2 ± 0.0 | −13.6 ± 0.1 |
| Gibbs, $\beta = 4$ | 2.11 ± 0.01 | 2.7 ± 0.0 | 11.0 ± 0.1 | −5.4 ± 0.1 | −12.8 ± 0.0 |
| Rényi-2, $\beta = 0.5$ | 2.25 ± 0.06 | 12.6 ± 0.8 | 14.9 ± 0.8 | 37.9 ± 0.2 | −2.0 ± 0.0 |
| Rényi-2, $\beta = 1$ | 1.25 ± 0.03 | −6.6 ± 0.3 | 5.2 ± 0.3 | 26.9 ± 0.1 | −1.2 ± 0.0 |
| Rényi-2, $\beta = 2$ | 0.50 ± 0.21 | −16.6 ± 1.5 | 0.6 ± 1.2 | 10.6 ± 0.2 | −0.5 ± 0.2 |
| Rényi-2, $\beta = 4$ | 0.66 ± 0.03 | −9.6 ± 0.8 | 0.3 ± 0.8 | 7.7 ± 0.1 | −0.7 ± 0.0 |

- $S_2$ identifies the ensemble of every trained thermal state. The distance to its own ensemble is at least 11 times smaller than to the other one, except for the Gibbs states at $\beta = 4$, where it is 2.4 times smaller.
- $m_x$ identifies the ensemble of all Gibbs states and of the Rényi-2 states at $\beta = 2$ and 4. At $\beta = 0.5$ and 1 the errors of the Rényi-2 states in $m_x$ are 0.015 and 0.005, while the two ensembles differ by only 0.002 and 0.012.

These are exact averages, traces over all 256 spin states, so they show the variational error alone. `vmc.csv` also has the averages from 65,536 samples. Their standard errors are below 0.001 for the energy per site and below 0.002 for $m_x$ and $C_{zz}$, and all 81 agree with the exact averages within 1.6 standard errors.

The [figure](comparison.pdf) shows $m_x$, $C_{zz}$, and the differences of $m_x$ and $S_2 / L$ from the Gibbs state against the energy, with lines for the exact states and symbols for the trained ones.

## Tables

| File | Contents |
|---|---|
| `vmc.csv` | trained states: exact and sampled averages, standard errors |
| `agreement.csv` | trained states: excess, differences from both ensembles at the same energy (`…_minus_gibbs`, `…_minus_renyi2`), and sampled minus exact averages in standard errors (`…_sigmas`) |
| `gibbs.csv`, `renyi.csv` | exact averages at 88 values of $\beta$ from 0 to infinity; `support` is the number of energies in the Rényi-2 state |
